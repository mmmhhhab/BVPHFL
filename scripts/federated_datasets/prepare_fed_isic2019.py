#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare a Fed-ISIC2019-style dataset from ISIC 2019 Challenge training files.

We treat "center" as the source dataset (metadata column usually named `dataset`),
and we split each center by patient/lesion (metadata column usually `lesion_id`)
into multiple FL clients.

Expected input files (put under datasets/ISIC2019 by default):
  datasets/ISIC2019/ISIC_2019_Training_Input/            # JPG images
  datasets/ISIC2019/ISIC_2019_Training_GroundTruth.csv   # one-hot labels per image
  datasets/ISIC2019/ISIC_2019_Training_Metadata.csv      # contains `dataset` and `lesion_id` if available

Output (default):
  datasets/fed_isic2019/
    manifest.json
    clients/client_00000/train.npz
    ...
    global/test.npz

Data format matches this repo:
- X is float32 NCHW, normalized with ImageNet mean/std
- y is int64 class index
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def read_ground_truth(path: Path) -> Tuple[Dict[str, int], List[str]]:
    """
    Returns:
      label_map: image_id -> class_idx
      class_names: ordered class columns
    """
    label_map: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "image" not in fieldnames:
            raise ValueError(f"GroundTruth CSV missing 'image' column: {path}")
        class_cols = [c for c in fieldnames if c != "image"]
        if not class_cols:
            raise ValueError(f"GroundTruth CSV has no class columns: {path}")
        for row in reader:
            img = row.get("image", "").strip()
            if not img:
                continue
            scores = []
            for c in class_cols:
                try:
                    scores.append(float(row.get(c, "0") or 0))
                except Exception:
                    scores.append(0.0)
            label = int(np.argmax(np.asarray(scores)))
            label_map[img] = label
    return label_map, class_cols


def pick_first_column(fieldnames: List[str], candidates: List[str]) -> str:
    lower = {f.lower(): f for f in fieldnames}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return ""


def read_metadata(path: Path) -> Dict[str, Dict[str, str]]:
    """
    Returns: image_id -> {center: str, patient: str}
    """
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "image" not in fieldnames:
            raise ValueError(f"Metadata CSV missing 'image' column: {path}")
        center_col = pick_first_column(fieldnames, ["dataset", "source", "center", "site"])
        patient_col = pick_first_column(fieldnames, ["lesion_id", "patient_id", "patient", "lesion"])
        if not center_col:
            print("[warn] metadata: no center column found (dataset/source/center/site); all samples will be 1 center")
        if not patient_col:
            print("[warn] metadata: no patient column found (lesion_id/patient_id/...); will treat each image as its own patient")

        meta: Dict[str, Dict[str, str]] = {}
        for row in reader:
            img = row.get("image", "").strip()
            if not img:
                continue
            center = row.get(center_col, "").strip() if center_col else "center0"
            if not center:
                center = "center0"
            patient = row.get(patient_col, "").strip() if patient_col else ""
            if not patient:
                patient = img
            meta[img] = {"center": center, "patient": patient}
    return meta


def split_patients(patients: List[str], test_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    patients = list(dict.fromkeys(patients))
    rng = np.random.RandomState(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_test = int(round(n * max(0.0, min(1.0, test_ratio))))
    n_test = min(max(n_test, 1), max(n - 1, 1)) if n >= 2 else 0
    test = patients[:n_test]
    train = patients[n_test:]
    return train, test


def chunk_list(values: List[str], n_chunks: int) -> List[List[str]]:
    if n_chunks <= 0:
        raise ValueError("n_chunks must be positive")
    chunks = [[] for _ in range(n_chunks)]
    for i, v in enumerate(values):
        chunks[i % n_chunks].append(v)
    return chunks


def load_image_chw(img_path: Path, image_size: int) -> np.ndarray:
    img = Image.open(str(img_path))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize((image_size, image_size), Image.BILINEAR)
    arr = (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)  # CHW
    return arr


def write_npz(path: Path, X: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), x=X.astype(np.float32), y=y.astype(np.int64))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="datasets", help="repo datasets/ root")
    ap.add_argument("--isic-root", type=str, default="datasets/ISIC2019", help="where ISIC2019 files live")
    ap.add_argument("--out-name", type=str, default="fed_isic2019", help="output folder name under data-root")
    ap.add_argument("--image-size", type=int, default=32, help="resize images to (image-size, image-size)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--clients-per-center", type=int, default=10)
    ap.add_argument("--patient-as-client", action="store_true")
    ap.add_argument("--max-patients-per-center", type=int, default=0, help="0=all; otherwise cap per center (after shuffle)")
    ap.add_argument("--max-images-per-center", type=int, default=0, help="0=all; otherwise cap per center")
    args = ap.parse_args()

    isic_root = Path(args.isic_root)
    img_dir = isic_root / "ISIC_2019_Training_Input"
    gt_csv = isic_root / "ISIC_2019_Training_GroundTruth.csv"
    meta_csv = isic_root / "ISIC_2019_Training_Metadata.csv"
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing image dir: {img_dir}")
    if not gt_csv.exists():
        raise FileNotFoundError(f"Missing ground truth csv: {gt_csv}")
    if not meta_csv.exists():
        raise FileNotFoundError(f"Missing metadata csv: {meta_csv}")

    out_root = Path(args.data_root) / args.out_name
    out_root.mkdir(parents=True, exist_ok=True)

    label_map, class_names = read_ground_truth(gt_csv)
    meta = read_metadata(meta_csv)

    # Build (center -> patient -> [(img,label)])
    by_center_patient: Dict[str, Dict[str, List[Tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    missing_meta = 0
    missing_label = 0
    for img, label in label_map.items():
        m = meta.get(img)
        if not m:
            missing_meta += 1
            center = "center0"
            patient = img
        else:
            center = m["center"]
            patient = m["patient"]
        by_center_patient[center][patient].append((img, label))
    if missing_meta:
        print(f"[warn] {missing_meta} images missing metadata; assigned to center0 with patient=image")
    if missing_label:
        print(f"[warn] {missing_label} images missing label; skipped")

    clients = []
    client_id = 0
    global_test_items: List[Tuple[str, int]] = []

    centers_sorted = sorted(by_center_patient.keys())
    for center_id, center in enumerate(centers_sorted):
        patients = list(by_center_patient[center].keys())
        rng = np.random.RandomState(args.seed + 1000 + center_id)
        rng.shuffle(patients)
        if args.max_patients_per_center and args.max_patients_per_center > 0:
            patients = patients[: int(args.max_patients_per_center)]

        train_patients, test_patients = split_patients(patients, args.test_ratio, seed=args.seed + 2000 + center_id)

        # Cap images per center if requested (apply after split, by truncating patient image lists)
        if args.max_images_per_center and args.max_images_per_center > 0:
            def _cap_items(p_list: List[str]) -> List[Tuple[str, int]]:
                items: List[Tuple[str, int]] = []
                for p in p_list:
                    items.extend(by_center_patient[center][p])
                    if len(items) >= int(args.max_images_per_center):
                        break
                return items[: int(args.max_images_per_center)]

            test_items = _cap_items(test_patients)
            # For training: keep patient grouping but cap by total images
            kept = set()
            count = 0
            for p in train_patients:
                imgs = by_center_patient[center][p]
                if count >= int(args.max_images_per_center):
                    break
                kept.add(p)
                count += len(imgs)
            train_patients = [p for p in train_patients if p in kept]
        else:
            test_items = [it for p in test_patients for it in by_center_patient[center][p]]

        global_test_items.extend(test_items)

        if args.patient_as_client:
            groups = [[p] for p in train_patients]
        else:
            groups = chunk_list(train_patients, int(args.clients_per_center))

        for grp in groups:
            if not grp:
                continue
            items = [it for p in grp for it in by_center_patient[center][p]]
            if not items:
                continue
            # materialize client arrays
            X_list = []
            y_list = []
            for img_id, lab in items:
                img_path = img_dir / f"{img_id}.jpg"
                if not img_path.exists():
                    # some distributions already include extension
                    alt = img_dir / img_id
                    if alt.exists():
                        img_path = alt
                    else:
                        continue
                arr = load_image_chw(img_path, int(args.image_size))
                X_list.append(arr)
                y_list.append(int(lab))
            if not X_list:
                continue
            X = np.stack(X_list, axis=0).astype(np.float32)
            # normalize
            X = (X - IMAGENET_MEAN) / IMAGENET_STD
            y = np.asarray(y_list, dtype=np.int64)
            out_rel = f"clients/client_{client_id:05d}/train.npz"
            write_npz(out_root / out_rel, X, y)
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

        print(f"[center] {center}: train_patients={len(train_patients)} test_patients={len(test_patients)} clients_now={client_id}")

    # global test
    X_list = []
    y_list = []
    for img_id, lab in global_test_items:
        img_path = img_dir / f"{img_id}.jpg"
        if not img_path.exists():
            alt = img_dir / img_id
            if alt.exists():
                img_path = alt
            else:
                continue
        arr = load_image_chw(img_path, int(args.image_size))
        X_list.append(arr)
        y_list.append(int(lab))
    if X_list:
        X = np.stack(X_list, axis=0).astype(np.float32)
        X = (X - IMAGENET_MEAN) / IMAGENET_STD
        y = np.asarray(y_list, dtype=np.int64)
    else:
        X = np.zeros((0, 3, int(args.image_size), int(args.image_size)), dtype=np.float32)
        y = np.zeros((0,), dtype=np.int64)
    write_npz(out_root / "global/test.npz", X, y)

    manifest = {
        "version": 1,
        "dataset": "fed_isic2019",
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
            "isic_root": str(isic_root),
            "ground_truth": str(gt_csv),
            "metadata": str(meta_csv),
            "image_dir": str(img_dir),
        },
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[done] wrote {out_root}/manifest.json")
    print(f"[done] n_clients={len(clients)} (suggest: mpirun -np {len(clients)} python run_exp.py --dataset fed_isic2019 ...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

