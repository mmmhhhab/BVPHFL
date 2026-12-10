#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a federated HAM10000 dataset with manifest/client npz files.

Input (default):
  datasets/HAM10000/HAM10000_metadata.csv
  datasets/HAM10000/images/*.jpg

Output (default):
  datasets/fed_ham10000/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def pick_first_col(columns: List[str], candidates: List[str]) -> str:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return ""


def split_patients(patients: List[str], test_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    pts = list(dict.fromkeys(patients))
    rng = np.random.RandomState(seed)
    rng.shuffle(pts)
    n = len(pts)
    n_test = int(round(n * max(0.0, min(1.0, test_ratio))))
    n_test = min(max(n_test, 1), max(n - 1, 1)) if n >= 2 else 0
    return pts[n_test:], pts[:n_test]


def chunk_list(values: List[str], n_chunks: int) -> List[List[str]]:
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive")
    out = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        out[i % n_chunks].append(v)
    return out


def load_image_chw(path: Path, image_size: int) -> np.ndarray:
    img = Image.open(str(path))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((image_size, image_size), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)  # CHW
    return arr


def write_npz(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=x.astype(np.float32), y=y.astype(np.int64))


def resolve_image_path(img_dir: Path, image_id: str) -> Path | None:
    p = img_dir / image_id
    if p.exists():
        return p
    if not image_id.lower().endswith(".jpg"):
        p2 = img_dir / f"{image_id}.jpg"
        if p2.exists():
            return p2
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets")
    ap.add_argument("--ham-root", type=str, default="datasets/HAM10000")
    ap.add_argument("--out-name", type=str, default="fed_ham10000")
    ap.add_argument("--image-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--clients-per-center", type=int, default=8)
    ap.add_argument("--patient-as-client", action="store_true")
    ap.add_argument("--max-patients-per-center", type=int, default=0)
    ap.add_argument("--max-images-per-center", type=int, default=0)
    args = ap.parse_args()

    ham_root = Path(args.ham_root)
    meta_csv = ham_root / "HAM10000_metadata.csv"
    img_dir = ham_root / "images"
    if not meta_csv.exists():
        raise FileNotFoundError(f"Missing metadata csv: {meta_csv}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing image dir: {img_dir}")

    out_root = Path(args.data_root) / args.out_name
    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_csv)
    cols = list(df.columns)
    image_col = pick_first_col(cols, ["image", "image_id"])
    label_col = pick_first_col(cols, ["label", "dx"])
    center_col = pick_first_col(cols, ["dataset", "source", "center", "site"])
    patient_col = pick_first_col(cols, ["lesion_id", "patient_id", "patient"])
    if not image_col:
        raise ValueError(f"Metadata missing image column, columns={cols}")
    if not label_col:
        raise ValueError(f"Metadata missing label/dx column, columns={cols}")
    if not center_col:
        center_col = ""
    if not patient_col:
        patient_col = ""

    # label map
    if pd.api.types.is_numeric_dtype(df[label_col]):
        class_values = sorted({int(v) for v in df[label_col].dropna().tolist()})
        label_map = {v: i for i, v in enumerate(class_values)}
        class_names = [str(v) for v in class_values]
        to_label = lambda v: label_map[int(v)]
    else:
        class_values = sorted({str(v).strip() for v in df[label_col].dropna().tolist()})
        label_map = {v: i for i, v in enumerate(class_values)}
        class_names = class_values
        to_label = lambda v: label_map[str(v).strip()]

    # center -> patient -> items[(image_id, label)]
    by_center_patient: Dict[str, Dict[str, List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    for _, row in df.iterrows():
        image_id = str(row[image_col]).strip()
        if not image_id:
            continue
        try:
            lab = int(to_label(row[label_col]))
        except Exception:
            continue
        center = str(row[center_col]).strip() if center_col else "center0"
        if not center:
            center = "center0"
        patient = str(row[patient_col]).strip() if patient_col else ""
        if not patient:
            patient = image_id
        by_center_patient[center][patient].append((image_id, lab))

    clients = []
    client_id = 0
    global_test_items: List[Tuple[str, int]] = []

    centers_sorted = sorted(by_center_patient.keys())
    for center_id, center in enumerate(centers_sorted):
        patients = list(by_center_patient[center].keys())
        rng = np.random.RandomState(args.seed + 1000 + center_id)
        rng.shuffle(patients)
        if int(args.max_patients_per_center or 0) > 0:
            patients = patients[: int(args.max_patients_per_center)]

        train_patients, test_patients = split_patients(
            patients, args.test_ratio, seed=args.seed + 2000 + center_id
        )

        if int(args.max_images_per_center or 0) > 0:
            max_images = int(args.max_images_per_center)

            def _cap_items(p_list: List[str]) -> List[Tuple[str, int]]:
                items: List[Tuple[str, int]] = []
                for p in p_list:
                    items.extend(by_center_patient[center][p])
                    if len(items) >= max_images:
                        break
                return items[:max_images]

            test_items = _cap_items(test_patients)
            kept = set()
            count = 0
            for p in train_patients:
                if count >= max_images:
                    break
                kept.add(p)
                count += len(by_center_patient[center][p])
            train_patients = [p for p in train_patients if p in kept]
        else:
            test_items = [it for p in test_patients for it in by_center_patient[center][p]]

        global_test_items.extend(test_items)

        groups = [[p] for p in train_patients] if args.patient_as_client else chunk_list(
            train_patients, int(args.clients_per_center)
        )
        for grp in groups:
            if not grp:
                continue
            items = [it for p in grp for it in by_center_patient[center][p]]
            if not items:
                continue
            x_list = []
            y_list = []
            for image_id, lab in items:
                img_path = resolve_image_path(img_dir, image_id)
                if img_path is None:
                    continue
                x_list.append(load_image_chw(img_path, int(args.image_size)))
                y_list.append(int(lab))
            if not x_list:
                continue
            x = np.stack(x_list, axis=0).astype(np.float32)
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
            y = np.asarray(y_list, dtype=np.int64)
            out_rel = f"clients/client_{client_id:05d}/train.npz"
            write_npz(out_root / out_rel, x, y)
            clients.append(
                {
                    "client_id": client_id,
                    "center_id": center_id,
                    "center_name": center,
                    "patient_ids": grp,
                    "train_npz": out_rel,
                }
            )
            client_id += 1

        print(
            f"[center] {center}: train_patients={len(train_patients)} "
            f"test_patients={len(test_patients)} clients_now={client_id}"
        )

    # global test
    x_list = []
    y_list = []
    for image_id, lab in global_test_items:
        img_path = resolve_image_path(img_dir, image_id)
        if img_path is None:
            continue
        x_list.append(load_image_chw(img_path, int(args.image_size)))
        y_list.append(int(lab))
    if x_list:
        x = np.stack(x_list, axis=0).astype(np.float32)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        y = np.asarray(y_list, dtype=np.int64)
    else:
        x = np.zeros((0, 3, int(args.image_size), int(args.image_size)), dtype=np.float32)
        y = np.zeros((0,), dtype=np.int64)
    write_npz(out_root / "global/test.npz", x, y)

    manifest = {
        "version": 1,
        "dataset": str(args.out_name),
        "source_dataset": "HAM10000",
        "n_centers": len(centers_sorted),
        "centers": [{"center_id": i, "center_name": n} for i, n in enumerate(centers_sorted)],
        "n_clients": len(clients),
        "clients": clients,
        "num_classes": len(class_names),
        "class_names": class_names,
        "input_shape": [3, int(args.image_size), int(args.image_size)],
        "global_test_npz": "global/test.npz",
        "split": {"test_ratio": float(args.test_ratio), "seed": int(args.seed)},
        "source": {
            "ham_root": str(ham_root),
            "metadata": str(meta_csv),
            "image_dir": str(img_dir),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

