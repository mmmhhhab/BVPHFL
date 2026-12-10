#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import pandas as pd


def read_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_all_summary(path: Path):
    df = pd.read_csv(path)
    return df[df["client"].astype(str) == "ALL"].iloc[0]


def parse_avg_round_latency(log_path: Path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    vals = [float(x) for x in re.findall(r"\[Round \d+\] 完成，耗时: ([0-9.]+)s", txt)]
    return (sum(vals) / len(vals)) if vals else None


def parse_prove_seconds(log_path: Path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    vals = [int(x) for x in re.findall(r"证明生成:\s*([0-9]+)\s*ms", txt)]
    return (max(vals) / 1000.0) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-dir", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    suite = Path(args.suite_dir)
    out_md = Path(args.out_md)

    attack_rows = []
    for ratio in ("r25", "r50"):
        csv_path = suite / "attack" / ratio / "summary" / "table_chain_gate_vs_ungated.csv"
        if csv_path.exists():
            attack_rows.extend(read_csv(csv_path))

    file_cases = read_csv(suite / "summary" / "file_cases.csv")
    chain_cases = read_csv(suite / "summary" / "chain_cases.csv")

    scale_rows = []
    for n in (4, 8, 16):
        file_case = next((r for r in file_cases if r["name"] == f"scale_clean_file_nodp_{n}c30r"), None)
        chain_case = next((r for r in chain_cases if r["name"] == f"scale_clean_chain_nodp_{n}c1r"), None)
        if not file_case or not chain_case:
            continue
        fsum = load_all_summary(Path(file_case["result_dir"]) / "summary.csv")
        verify = json.load(open(Path("results/chain_agg_verify") / chain_case["job_id"] / "onchain_verify" / "round_0000" / "verify_result.json", "r", encoding="utf-8"))
        nonrec = json.load(open(Path("results/chain_agg_verify") / chain_case["job_id"] / "onchain_verify_nonrec" / "nonrecursive_summary.json", "r", encoding="utf-8"))
        prove_s = parse_prove_seconds(Path(chain_case["log_file"]))
        scale_rows.append({
            "clients": n,
            "final_proxy_acc_pct": round(float(fsum["final_proxy_acc"]) * 100.0, 2),
            "best_proxy_acc_pct": round(float(fsum["best_proxy_acc"]) * 100.0, 2),
            "recursive_gas": int(verify["gas_used"]),
            "recursive_calldata_bytes": int(verify["calldata_bytes"]),
            "recursive_verify_tx_ms": int(verify["verify_tx_ms"]),
            "avg_prove_per_client_s": round((prove_s / n) if prove_s else 0.0, 2),
            "nonrec_total_gas": int(nonrec["gas_used_sum"]),
            "gas_ratio_vs_recursive": round(int(nonrec["gas_used_sum"]) / int(verify["gas_used"]), 2),
        })

    hetero_rows = []
    name_map = {
        "hetero_s1_file_4c30r": ("S1", "HeartMLP", "HeartMLP", "hetero_s1_chain_4c1r"),
        "hetero_s2_file_4c30r": ("S2", "HeartMLPWide", "HeartMLP", "hetero_s2_chain_4c1r"),
        "hetero_s3_file_4c30r": ("S3", "HeartMLP", "HeartMLPWide", "hetero_s3_chain_4c1r"),
    }
    for fname, (scenario, priv, proxy, cname) in name_map.items():
        file_case = next((r for r in file_cases if r["name"] == fname), None)
        chain_case = next((r for r in chain_cases if r["name"] == cname), None)
        if not file_case:
            continue
        fsum = load_all_summary(Path(file_case["result_dir"]) / "summary.csv")
        row = {
            "scenario": scenario,
            "private_model": priv,
            "proxy_model": proxy,
            "final_proxy_acc_pct": round(float(fsum["final_proxy_acc"]) * 100.0, 2),
            "best_proxy_acc_pct": round(float(fsum["best_proxy_acc"]) * 100.0, 2),
            "avg_round_time_s": round(parse_avg_round_latency(Path(file_case["log_file"])) or 0.0, 2),
            "chain_status": "not-run",
            "recursive_gas": "",
            "recursive_calldata_bytes": "",
            "recursive_verify_tx_ms": "",
            "nonrec_total_gas": "",
            "gas_ratio_vs_recursive": "",
        }
        if chain_case and chain_case["rc"] == "0":
            verify = json.load(open(Path("results/chain_agg_verify") / chain_case["job_id"] / "onchain_verify" / "round_0000" / "verify_result.json", "r", encoding="utf-8"))
            nonrec = json.load(open(Path("results/chain_agg_verify") / chain_case["job_id"] / "onchain_verify_nonrec" / "nonrecursive_summary.json", "r", encoding="utf-8"))
            row.update({
                "chain_status": "ok",
                "recursive_gas": int(verify["gas_used"]),
                "recursive_calldata_bytes": int(verify["calldata_bytes"]),
                "recursive_verify_tx_ms": int(verify["verify_tx_ms"]),
                "nonrec_total_gas": int(nonrec["gas_used_sum"]),
                "gas_ratio_vs_recursive": round(int(nonrec["gas_used_sum"]) / int(verify["gas_used"]), 2),
            })
        hetero_rows.append(row)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open("w", encoding="utf-8") as f:
        f.write("# Maternal Health remaining-suite summary\n\n")
        f.write(f"结果目录：`{suite}`\n\n")

        f.write("## 1. Forged 30-round gated vs ungated\n\n")
        if attack_rows:
            cols = list(attack_rows[0].keys())
            f.write("| " + " | ".join(cols) + " |\n")
            f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
            for row in attack_rows:
                f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")
        else:
            f.write("未完成。\n")

        f.write("\n## 2. Scalability\n\n")
        if scale_rows:
            cols = list(scale_rows[0].keys())
            f.write("| " + " | ".join(cols) + " |\n")
            f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
            for row in scale_rows:
                f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")
        else:
            f.write("未完成。\n")

        f.write("\n## 3. Heterogeneity\n\n")
        if hetero_rows:
            cols = list(hetero_rows[0].keys())
            f.write("| " + " | ".join(cols) + " |\n")
            f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
            for row in hetero_rows:
                f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")
        else:
            f.write("未完成。\n")

    print(out_md)


if __name__ == "__main__":
    raise SystemExit(main())
