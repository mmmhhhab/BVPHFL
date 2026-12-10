#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client import init_model
from utils import evaluate_model_detailed


def fmt(vals: List[float], pct: bool = False, nd: int = 2) -> str:
    mean = st.mean(vals)
    sd = st.pstdev(vals) if len(vals) > 1 else 0.0
    if pct:
        mean *= 100.0
        sd *= 100.0
    return f"{mean:.{nd}f} ± {sd:.{nd}f}"


def parse_config(cfg_path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in cfg_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k] = v
    return out


def locate_seed_root(base: Path, seed: int, mode: str) -> Path:
    name = "ppg_proxyfl_file_50r_stable" if mode == "ProxyFL" else "ppg_zkproxy_chain_50r_stable"
    root = base / f"seed_{seed}" / name
    if not root.exists():
        raise FileNotFoundError(root)
    return root


def seed_model_dir(case_root: Path) -> Path:
    hits = list(case_root.rglob("seed_*"))
    if not hits:
        raise FileNotFoundError(f"no seed dir under {case_root}")
    return hits[0]


def load_testset():
    mani = json.loads((ROOT / "datasets" / "fed_ppg_dalia_female_8c" / "manifest.json").read_text(encoding="utf-8"))
    npz = np.load(ROOT / "datasets" / "fed_ppg_dalia_female_8c" / mani["global_test_npz"])
    return mani, npz["x"], npz["y"]


def evaluate_case(case_root: Path, proxy_model_type: str):
    seed_dir = seed_model_dir(case_root)
    model_files = sorted(seed_dir.glob("final_proxy_model_client*.pt"))
    if not model_files:
        raise FileNotFoundError(f"no final proxy model in {seed_dir}")
    model_path = model_files[0]
    mani, x, y = load_testset()
    model = init_model(proxy_model_type, int(mani["input_shape"][0]), int(mani["num_classes"])).cpu().eval()
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    return evaluate_model_detailed(model, (x, y), SimpleNamespace(dataset="fed_ppg_dalia_female_8c"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    run_root = Path(args.run_root).resolve()
    out_md = Path(args.out_md).resolve()
    out_csv = out_md.with_suffix(".csv")
    cfg = parse_config(run_root / "config.env")
    seeds = [int(x) for x in cfg["SEEDS"].split()]
    proxy_model = cfg["PROXY_MODEL"]

    rows = []
    for mode in ("ProxyFL", "ZKProxy"):
        metrics = []
        for seed in seeds:
            case_root = locate_seed_root(run_root, seed, mode)
            metrics.append(evaluate_case(case_root, proxy_model))
        rows.append({
            "dataset": "PPG-DaLiA (female-only)",
            "mode": mode,
            "accuracy": fmt([m["accuracy"] for m in metrics], pct=True),
            "macro_f1": fmt([m["macro_f1"] for m in metrics], nd=4),
            "auc": fmt([m["auc"] for m in metrics], nd=4),
            "sensitivity": fmt([m["sensitivity"] for m in metrics], nd=4),
            "specificity": fmt([m["specificity"] for m in metrics], nd=4),
            "seeds": ",".join(str(s) for s in seeds),
        })

    fields = ["dataset", "mode", "accuracy", "macro_f1", "auc", "sensitivity", "specificity", "seeds"]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    lines = [
        "# PPG-DaLiA (female-only) stable compare, 5 seeds",
        "",
        "## Config",
        "",
    ]
    for k in sorted(cfg):
        lines.append(f"- {k}={cfg[k]}")
    lines += [
        "",
        "## Metrics (mean ± std)",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join(["---"] * len(fields)) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r[k]) for k in fields) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out_md)


if __name__ == "__main__":
    main()
