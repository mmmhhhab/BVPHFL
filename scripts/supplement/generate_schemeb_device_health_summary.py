#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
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

DEFAULT_MODEL = {
    "fed_ninfea_8c": "cnn1",
    "fed_ctu_uhb_ctg_8c": "cnn1",
    "fed_ppg_dalia_female_8c": "cnn1",
    "fed_maternal_health_4c": "HeartMLP",
}

DEVICE_PROFILES = {
    "apple_watch_s8_45mm": {
        "vendor": "Apple",
        "platform": "watchOS",
        "device": "Apple Watch Series 8 (45mm)",
        "device_class": "wearable",
        "battery_mah": 308.0,
        "battery_v": 3.87,
        "power_idle_w": 0.18,
        "power_max_w": 0.95,
    },
    "galaxy_watch5_44mm": {
        "vendor": "Samsung",
        "platform": "Wear OS",
        "device": "Galaxy Watch5 (44mm)",
        "device_class": "wearable",
        "battery_mah": 410.0,
        "battery_v": 3.85,
        "power_idle_w": 0.22,
        "power_max_w": 1.10,
    },
    "pixel_watch2": {
        "vendor": "Google",
        "platform": "Wear OS",
        "device": "Pixel Watch 2",
        "device_class": "wearable",
        "battery_mah": 306.0,
        "battery_v": 3.87,
        "power_idle_w": 0.20,
        "power_max_w": 1.00,
    },
    "pixel_7": {
        "vendor": "Google",
        "platform": "Android",
        "device": "Pixel 7",
        "device_class": "smartphone",
        "battery_mah": 4355.0,
        "battery_v": 3.85,
        "power_idle_w": 0.65,
        "power_max_w": 4.50,
    },
}


def latest_dir(root: Path, pattern: str) -> Path:
    hits = sorted(root.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not hits:
        raise FileNotFoundError(f"no match for pattern: {pattern}")
    return hits[0]


def fmt(v, nd: int = 4) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return ""
        if abs(v) >= 100:
            return f"{v:.2f}"
        return f"{v:.{nd}f}"
    return str(v)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_model_type_from_result_dir(result_dir: Path, dataset_key: str) -> str:
    m = re.search(r"_xm_([^_]+)_bs_", str(result_dir))
    if m:
        return m.group(1)
    return DEFAULT_MODEL[dataset_key]


def find_case_health_dirs(strict_dir: Path) -> Dict[Tuple[str, str], Path]:
    out: Dict[Tuple[str, str], Path] = {}
    for p in strict_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        mode = None
        if "_proxyfl_" in name:
            mode = "ProxyFL"
        elif "_zkproxy_" in name:
            mode = "ZKProxy"
        if mode is None:
            continue
        manifest = list(p.glob("fed_*"))
        if not manifest:
            continue
        dataset_key = manifest[0].name
        out[(dataset_key, mode)] = p
    return out


def load_global_test(dataset_key: str, root: Path) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
    ds_root = root / "datasets" / dataset_key
    manifest = json.loads((ds_root / "manifest.json").read_text(encoding="utf-8"))
    test_rel = manifest["global_test_npz"]
    npz = torch.load if False else None  # keep linter quiet in old envs
    import numpy as np

    data = np.load(ds_root / test_rel)
    x = torch.from_numpy(data["x"]).float()
    y = torch.from_numpy(data["y"]).long()
    return x, y, manifest


def evaluate_saved_proxy(case_dir: Path, dataset_key: str, root: Path) -> Dict[str, Optional[float]]:
    result_dirs = list(case_dir.rglob("seed_0"))
    if not result_dirs:
        raise FileNotFoundError(f"missing seed_0 dir under {case_dir}")
    result_dir = result_dirs[0]
    model_path = result_dir / "final_proxy_model_client0.pt"
    if not model_path.exists():
        alts = sorted(result_dir.glob("final_proxy_model_client*.pt"))
        if not alts:
            raise FileNotFoundError(f"missing final proxy model under {result_dir}")
        model_path = alts[0]

    x, y, manifest = load_global_test(dataset_key, root)
    in_channel = int(manifest["input_shape"][0])
    n_class = int(manifest["num_classes"])
    model_type = parse_model_type_from_result_dir(result_dir, dataset_key)
    model = init_model(model_type, in_channel, n_class).cpu().eval()
    state = torch.load(model_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    metrics = evaluate_model_detailed(model, (x.numpy(), y.numpy()), SimpleNamespace(dataset=dataset_key))
    return metrics


def collect_health_rows(strict_dir: Path, root: Path) -> List[Dict[str, object]]:
    case_map = find_case_health_dirs(strict_dir)
    rows = []
    for dataset_key in DISPLAY:
        for mode in ("ProxyFL", "ZKProxy"):
            case_dir = case_map.get((dataset_key, mode))
            if case_dir is None:
                continue
            metrics = evaluate_saved_proxy(case_dir, dataset_key, root)
            row = {
                "dataset": DISPLAY[dataset_key],
                "dataset_key": dataset_key,
                "mode": mode,
                "proxy_accuracy_pct": float(metrics["accuracy"]) * 100.0 if metrics.get("accuracy") is not None else None,
                "proxy_macro_f1": metrics.get("macro_f1"),
                "proxy_auc": metrics.get("auc"),
                "proxy_sensitivity": metrics.get("sensitivity"),
                "proxy_specificity": metrics.get("specificity"),
                "proxy_low_ph_recall": metrics.get("low_ph_recall"),
                "proxy_high_risk_recall": metrics.get("high_risk_recall"),
            }
            rows.append(row)
    order = list(DISPLAY.values())
    rows.sort(key=lambda r: (order.index(r["dataset"]), 0 if r["mode"] == "ProxyFL" else 1))
    return rows


def load_device_profile_metrics(device_profile_csv: Path) -> Dict[str, Dict[str, object]]:
    rows = read_csv(device_profile_csv)
    out: Dict[str, Dict[str, object]] = {}
    reverse_display = {v: k for k, v in DISPLAY.items()}
    for row in rows:
        if row["category"] != "chain_proof":
            continue
        ds_name = row["dataset"]
        ds_key = reverse_display.get(ds_name)
        if not ds_key:
            continue
        out[ds_key] = {
            "recursive_avg_prove_per_client_s": float(row["recursive_avg_prove_per_client_s"]) if row["recursive_avg_prove_per_client_s"] else None,
            "recursive_total_prove_s": float(row["recursive_total_prove_s"]) if row["recursive_total_prove_s"] else None,
            "recursive_proof_size_kb": float(row["recursive_proof_size_kb"]) if row["recursive_proof_size_kb"] else None,
            "recursive_calldata_bytes": int(float(row["recursive_calldata_bytes"])) if row["recursive_calldata_bytes"] else None,
            "recursive_gas": int(float(row["recursive_gas"])) if row["recursive_gas"] else None,
            "recursive_verify_tx_ms": int(float(row["recursive_verify_tx_ms"])) if row["recursive_verify_tx_ms"] else None,
        }
    return out


def load_energy_base_rows(energy_csv: Path) -> List[Dict[str, object]]:
    rows = read_csv(energy_csv)
    out = []
    reverse_display = {v: k for k, v in DISPLAY.items()}
    for row in rows:
        ds_key = row["dataset_key"] if row.get("dataset_key") else reverse_display.get(row["dataset"])
        out.append({
            "dataset": row["dataset"],
            "dataset_key": ds_key,
            "private_model": row["private_model"],
            "proxy_model": row["proxy_model"],
            "private_params": int(float(row["private_params"])),
            "proxy_params": int(float(row["proxy_params"])),
            "mean_wall_s": float(row["mean_wall_s"]),
            "mean_peak_rss_mb": float(row["mean_peak_rss_mb"]),
            "mean_avg_cpu_percent": float(row["mean_avg_cpu_percent"]),
            "host_cpu_logical": int(float(row["host_cpu_logical"])),
        })
    return out


def simulate_specific_devices(energy_rows: List[Dict[str, object]], proof_map: Dict[str, Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for base in energy_rows:
        util_frac = min(1.0, max(0.0, float(base["mean_avg_cpu_percent"]) / (100.0 * max(1, int(base["host_cpu_logical"])))))
        for profile_key, profile in DEVICE_PROFILES.items():
            battery_wh = profile["battery_mah"] / 1000.0 * profile["battery_v"]
            battery_j = battery_wh * 3600.0
            power_w = profile["power_idle_w"] + util_frac * (profile["power_max_w"] - profile["power_idle_w"])
            energy_j = float(base["mean_wall_s"]) * power_w
            battery_pct = energy_j / battery_j * 100.0 if battery_j > 0 else None
            rounds_per_charge = battery_j / energy_j if energy_j > 0 else None
            proof = proof_map.get(str(base["dataset_key"]), {})
            out.append({
                "dataset": base["dataset"],
                "dataset_key": base["dataset_key"],
                "device_profile": profile_key,
                "vendor": profile["vendor"],
                "platform": profile["platform"],
                "device": profile["device"],
                "device_class": profile["device_class"],
                "private_model": base["private_model"],
                "proxy_model": base["proxy_model"],
                "private_params": base["private_params"],
                "proxy_params": base["proxy_params"],
                "training_time_per_round_s": base["mean_wall_s"],
                "peak_rss_mb": base["mean_peak_rss_mb"],
                "sim_util_frac": util_frac,
                "power_idle_w": profile["power_idle_w"],
                "power_max_w": profile["power_max_w"],
                "sim_power_w": power_w,
                "battery_mah": profile["battery_mah"],
                "battery_v": profile["battery_v"],
                "sim_energy_j_per_round": energy_j,
                "sim_battery_pct_per_round": battery_pct,
                "sim_rounds_per_charge": rounds_per_charge,
                "delegated_avg_prove_per_client_s": proof.get("recursive_avg_prove_per_client_s"),
                "delegated_total_prove_per_round_s": proof.get("recursive_total_prove_s"),
                "recursive_proof_size_kb": proof.get("recursive_proof_size_kb"),
                "recursive_calldata_bytes": proof.get("recursive_calldata_bytes"),
                "recursive_gas": proof.get("recursive_gas"),
                "recursive_verify_tx_ms": proof.get("recursive_verify_tx_ms"),
            })
    order = list(DISPLAY.values())
    out.sort(key=lambda r: (order.index(r["dataset"]), r["device_profile"]))
    return out


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def build_md(
    out_md: Path,
    *,
    health_rows: List[Dict[str, object]],
    device_rows: List[Dict[str, object]],
    strict_dir: Path,
    device_profile_dir: Path,
    energy_dir: Path,
) -> None:
    device_fields = [
        "dataset", "device", "vendor", "platform", "device_class",
        "training_time_per_round_s", "peak_rss_mb",
        "sim_energy_j_per_round", "sim_battery_pct_per_round", "sim_rounds_per_charge",
        "delegated_avg_prove_per_client_s", "delegated_total_prove_per_round_s",
        "recursive_proof_size_kb", "recursive_verify_tx_ms", "recursive_gas",
    ]
    health_fields = [
        "dataset", "mode", "proxy_accuracy_pct", "proxy_macro_f1", "proxy_auc",
        "proxy_sensitivity", "proxy_specificity", "proxy_low_ph_recall", "proxy_high_risk_recall",
    ]

    lines = [
        "# Scheme-B summary: specific-device simulation + health-task metrics",
        "",
        "## 1. Device simulation assumption",
        "",
        "本文件将设备侧能耗改为**具体设备假设模拟**，而不是抽象的统一 300 mAh profile。",
        "注意：这些仍是 **simulation**, 不是 Apple / Android 真机实测；证明仍按**委托证明端**统计。",
        "",
        "| profile | vendor | platform | device | class | battery | power envelope |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, profile in DEVICE_PROFILES.items():
        lines.append(
            f"| {key} | {profile['vendor']} | {profile['platform']} | {profile['device']} | "
            f"{profile['device_class']} | {profile['battery_mah']:.0f} mAh × {profile['battery_v']:.2f} V | "
            f"{profile['power_idle_w']:.2f}–{profile['power_max_w']:.2f} W |"
        )

    lines += [
        "",
        "## 2. Health-task metrics (proxy model, final saved checkpoint, offline re-evaluated)",
        "",
        "这里统一从最终 `final_proxy_model_client0.pt` 离线重算，避免旧 md/旧 csv 口径不一致。",
        "",
        "| " + " | ".join(health_fields) + " |",
        "|" + "|".join(["---"] * len(health_fields)) + "|",
    ]
    for row in health_rows:
        lines.append("| " + " | ".join(fmt(row.get(k), 4) for k in health_fields) + " |")

    lines += [
        "",
        "说明：",
        "- `proxy_low_ph_recall` 重点用于 **CTU-UHB low-pH** 任务；其余数据集该列可为空。",
        "- `proxy_high_risk_recall` 重点用于 **Maternal Health high-risk** 任务；其余数据集该列可为空。",
        "- `proxy_sensitivity` / `proxy_specificity` 仍保留为统一健康任务指标。",
        "",
        "## 3. Specific-device simulated training cost + delegated proof cost",
        "",
        "这一节只作为**资源评估**使用；其中 proving 开销是 **delegated prover / workstation-side**，不计入 wearable 本地能耗。",
        "因此 CTU / PPG 在这类 profile run 中出现的较弱 accuracy 不应作为 clinical-performance 主 claim。",
        "",
        "| " + " | ".join(device_fields) + " |",
        "|" + "|".join(["---"] * len(device_fields)) + "|",
    ]
    for row in device_rows:
        lines.append("| " + " | ".join(fmt(row.get(k), 4) for k in device_fields) + " |")

    lines += [
        "",
        "## 4. How to cite these numbers in the paper",
        "",
        "- 设备侧表述建议写成：**specific-device simulated wearable/mobile energy under reference battery and power envelopes**。",
        "- 证明侧表述建议写成：**delegated proof generation time** / **prover-side proof cost**。",
        "- `CTU-UHB` 和 `PPG-DaLiA` 在本文件的资源表中建议只作为 **resource-profile run** 使用，不作为 clinical-performance 主结论。",
        "",
        "## Source directories",
        "",
        f"- strict compare: `{strict_dir}`",
        f"- device profile: `{device_profile_dir}`",
        f"- wearable energy suite: `{energy_dir}`",
        "",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--strict-dir", default="")
    ap.add_argument("--device-profile-dir", default="")
    ap.add_argument("--energy-dir", default="")
    ap.add_argument("--out-md", default="results/schemeb_device_health_summary_20260526.md")
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    strict_dir = Path(args.strict_dir).resolve() if args.strict_dir else latest_dir(root / "results", "strict_compare_local4_*")
    device_profile_dir = Path(args.device_profile_dir).resolve() if args.device_profile_dir else latest_dir(root / "results", "device_profile_suite_*")
    energy_dir = Path(args.energy_dir).resolve() if args.energy_dir else latest_dir(root / "results", "wearable_energy_sim_suite_*")

    health_rows = collect_health_rows(strict_dir, root)
    proof_map = load_device_profile_metrics(device_profile_dir / "device_profile_summary.csv")
    energy_rows = load_energy_base_rows(energy_dir / "wearable_energy_summary.csv")
    device_rows = simulate_specific_devices(energy_rows, proof_map)

    out_md = (root / args.out_md).resolve()
    out_md.parent.mkdir(parents=True, exist_ok=True)
    write_csv(out_md.with_suffix(".health.csv"), health_rows)
    write_csv(out_md.with_suffix(".device.csv"), device_rows)
    build_md(
        out_md,
        health_rows=health_rows,
        device_rows=device_rows,
        strict_dir=strict_dir,
        device_profile_dir=device_profile_dir,
        energy_dir=energy_dir,
    )
    print(out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
