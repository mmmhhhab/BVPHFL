#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client import init_model
from utils import evaluate_model_detailed


DISPLAY = {
    "fed_ninfea_8c": "NInFEA",
    "fed_ctu_uhb_ctg_8c": "CTU-UHB Intrapartum CTG",
    "fed_ppg_dalia_female_8c": "PPG-DaLiA (female-only)",
    "fed_maternal_health_4c": "Maternal Health Risk Dataset",
}


def fmt_mean_std(vals: List[float], pct: bool = False, nd: int = 2) -> str:
    if not vals:
        return ""
    x = [float(v) for v in vals if v is not None]
    if not x:
        return ""
    mean = st.mean(x)
    sd = st.pstdev(x) if len(x) > 1 else 0.0
    if pct:
        mean *= 100.0
        sd *= 100.0
    return f"{mean:.{nd}f} ± {sd:.{nd}f}"


def locate_case_root(base: Path, dataset_key: str, mode: str) -> Path:
    tag_map = {
        ("fed_ninfea_8c", "ProxyFL"): "ninfea_proxyfl_file_30r",
        ("fed_ninfea_8c", "ZKProxy"): "ninfea_zkproxy_chain_30r",
        ("fed_ctu_uhb_ctg_8c", "ProxyFL"): "ctu_proxyfl_file_30r",
        ("fed_ctu_uhb_ctg_8c", "ZKProxy"): "ctu_zkproxy_chain_30r",
        ("fed_ppg_dalia_female_8c", "ProxyFL"): "ppg_proxyfl_file_30r",
        ("fed_ppg_dalia_female_8c", "ZKProxy"): "ppg_zkproxy_chain_30r",
        ("fed_maternal_health_4c", "ProxyFL"): "maternal_proxyfl_file_30r",
        ("fed_maternal_health_4c", "ZKProxy"): "maternal_zkproxy_chain_30r",
    }
    name = tag_map[(dataset_key, mode)]
    p = base / name
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def parse_model_type(result_seed_dir: Path) -> str:
    s = str(result_seed_dir)
    import re
    m = re.search(r"_xm_([^_]+)_bs_", s)
    if not m:
        raise RuntimeError(f"cannot parse proxy model type from {s}")
    return m.group(1)


def load_manifest(dataset_key: str) -> Dict:
    import json
    return json.loads((ROOT / "datasets" / dataset_key / "manifest.json").read_text(encoding="utf-8"))


def load_global_test(dataset_key: str):
    import numpy as np
    mani = load_manifest(dataset_key)
    npz = ROOT / "datasets" / dataset_key / mani["global_test_npz"]
    data = np.load(npz)
    return data["x"], data["y"], mani


def evaluate_seed_case(case_root: Path, dataset_key: str, seed: int) -> Dict[str, Optional[float]]:
    seed_dirs = list(case_root.rglob(f"seed_{seed}"))
    if not seed_dirs:
        raise FileNotFoundError(f"seed_{seed} not found under {case_root}")
    seed_dir = seed_dirs[0]
    model_candidates = sorted(seed_dir.glob("final_proxy_model_client*.pt"))
    if not model_candidates:
        raise FileNotFoundError(f"no final proxy model under {seed_dir}")
    model_path = model_candidates[0]
    x, y, mani = load_global_test(dataset_key)
    model_type = parse_model_type(seed_dir)
    in_channel = int(mani["input_shape"][0])
    n_class = int(mani["num_classes"])
    model = init_model(model_type, in_channel, n_class).cpu().eval()
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    return evaluate_model_detailed(model, (x, y), SimpleNamespace(dataset=dataset_key))


def gather_all(seeds_map: Dict[int, Path]) -> List[Dict[str, object]]:
    rows = []
    for dataset_key, dataset_name in DISPLAY.items():
        for mode in ("ProxyFL", "ZKProxy"):
            per_seed = []
            for seed, base in sorted(seeds_map.items()):
                case_root = locate_case_root(base, dataset_key, mode)
                metrics = evaluate_seed_case(case_root, dataset_key, seed)
                per_seed.append((seed, metrics))
            row = {
                "dataset": dataset_name,
                "mode": mode,
                "accuracy": fmt_mean_std([m["accuracy"] for _, m in per_seed], pct=True),
                "macro_f1": fmt_mean_std([m["macro_f1"] for _, m in per_seed], pct=False, nd=4),
                "auc": fmt_mean_std([m["auc"] for _, m in per_seed], pct=False, nd=4),
                "sensitivity": fmt_mean_std([m["sensitivity"] for _, m in per_seed], pct=False, nd=4),
                "specificity": fmt_mean_std([m["specificity"] for _, m in per_seed], pct=False, nd=4),
                "low_pH_recall": fmt_mean_std([m["low_ph_recall"] for _, m in per_seed if m.get("low_ph_recall") is not None], pct=False, nd=4),
                "high_risk_recall": fmt_mean_std([m["high_risk_recall"] for _, m in per_seed if m.get("high_risk_recall") is not None], pct=False, nd=4),
                "seeds": ",".join(str(s) for s, _ in per_seed),
            }
            rows.append(row)
    return rows


def write_outputs(rows: List[Dict[str, object]], out_md: Path, out_csv: Path) -> None:
    fields = ["dataset", "mode", "accuracy", "macro_f1", "auc", "sensitivity", "specificity", "low_pH_recall", "high_risk_recall", "seeds"]
    all_seeds = sorted({int(s) for r in rows for s in str(r.get("seeds", "")).split(",") if str(s).strip() != ""})
    seed_label = "/".join(str(s) for s in all_seeds) if all_seeds else "multi-seed"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    lines = [
        f"# Local4 women-centric health metrics (seed {seed_label}, mean ± std)",
        "",
        "说明：",
        "- 指标由最终保存的 `final_proxy_model_client0.pt` 离线重算，统一口径。",
        "- `accuracy` 以百分比表示；其余指标为 [0,1]。",
        "- `low_pH_recall` 仅适用于 CTU-UHB；`high_risk_recall` 仅适用于 Maternal Health。",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join(["---"] * len(fields)) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in fields) + " |")
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_seed_dir_arg(raw: str) -> Tuple[int, Path]:
    if "=" not in raw:
        raise ValueError(f"invalid --seed-dir '{raw}', expected SEED=PATH")
    seed_s, path_s = raw.split("=", 1)
    return int(seed_s), Path(path_s).resolve()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed0-dir")
    ap.add_argument("--seed1-dir")
    ap.add_argument("--seed2-dir")
    ap.add_argument("--seed-dir", action="append", default=[],
                    help="Additional or replacement seed mapping in the form SEED=PATH")
    ap.add_argument("--out-md", default="results/local4_multiseed_health_20260526.md")
    args = ap.parse_args()

    seeds_map: Dict[int, Path] = {}
    if args.seed0_dir:
        seeds_map[0] = Path(args.seed0_dir).resolve()
    if args.seed1_dir:
        seeds_map[1] = Path(args.seed1_dir).resolve()
    if args.seed2_dir:
        seeds_map[2] = Path(args.seed2_dir).resolve()
    for item in args.seed_dir:
        seed, path = parse_seed_dir_arg(item)
        seeds_map[seed] = path
    if not seeds_map:
        ap.error("at least one seed directory must be provided")
    rows = gather_all(seeds_map)
    out_md = Path(args.out_md).resolve()
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_csv = out_md.with_suffix(".csv")
    write_outputs(rows, out_md, out_csv)
    print(out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
