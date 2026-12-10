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


def parse_prove_seconds(log_path: Path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    vals = [int(x) for x in re.findall(r"证明生成:\s*([0-9]+)\s*ms", txt)]
    return (max(vals) / 1000.0) if vals else None


def collect_rows(base_suite: Path, extra_suite: Path):
    rows = []

    # base 4/8/16
    base_file_map = {
        4: base_suite / "scale_clean_file_nodp_4c30r" / "summary.csv",
        8: base_suite / "scale_clean_file_nodp_8c30r" / "summary.csv",
        16: base_suite / "scale_clean_file_nodp_16c30r" / "summary.csv",
    }
    base_chain_map = {
        4: ("maternal_scale_clean_chain_nodp_4c1r_20260518_205520", base_suite / "logs" / "scale_clean_chain_nodp_4c1r.log"),
        8: ("maternal_scale_clean_chain_nodp_8c1r_20260518_205520", base_suite / "logs" / "scale_clean_chain_nodp_8c1r.log"),
        16: ("maternal_scale_clean_chain_nodp_16c1r_20260518_205520", base_suite / "logs" / "scale_clean_chain_nodp_16c1r.log"),
    }

    for n in [4, 8, 16]:
        fsum = load_all_summary(base_file_map[n])
        job_id, log_path = base_chain_map[n]
        verify = json.load(open(Path("results/chain_agg_verify") / job_id / "onchain_verify" / "round_0000" / "verify_result.json", "r", encoding="utf-8"))
        nonrec = json.load(open(Path("results/chain_agg_verify") / job_id / "onchain_verify_nonrec" / "nonrecursive_summary.json", "r", encoding="utf-8"))
        prove_s = parse_prove_seconds(log_path)
        rows.append({
            "clients": n,
            "final_proxy_acc_pct": round(float(fsum["final_proxy_acc"]) * 100.0, 2),
            "best_proxy_acc_pct": round(float(fsum["best_proxy_acc"]) * 100.0, 2),
            "recursive_gas": int(verify["gas_used"]),
            "recursive_calldata_bytes": int(verify["calldata_bytes"]),
            "recursive_verify_tx_ms": int(verify["verify_tx_ms"]),
            "avg_prove_per_client_s": round((prove_s / n) if prove_s else 0.0, 2),
            "nonrec_total_gas": int(nonrec["gas_used_sum"]),
            "nonrec_total_calldata_bytes": int(nonrec["calldata_bytes_sum"]),
            "nonrec_total_verify_tx_ms": int(nonrec["verify_tx_ms_sum"]),
            "gas_ratio_vs_recursive": round(int(nonrec["gas_used_sum"]) / int(verify["gas_used"]), 2),
        })

    # extra 32/50
    file_cases = read_csv(extra_suite / "summary" / "file_cases.csv")
    chain_cases = read_csv(extra_suite / "summary" / "chain_cases.csv")
    for n in [32, 50]:
        fcase = next((r for r in file_cases if r["name"] == f"scale_clean_file_nodp_{n}c30r"), None)
        ccase = next((r for r in chain_cases if r["name"] == f"scale_clean_chain_nodp_{n}c1r"), None)
        if not fcase or not ccase:
            continue
        fsum = load_all_summary(Path(fcase["result_dir"]) / "summary.csv")
        job_id = ccase["job_id"]
        verify = json.load(open(Path("results/chain_agg_verify") / job_id / "onchain_verify" / "round_0000" / "verify_result.json", "r", encoding="utf-8"))
        nonrec = json.load(open(Path("results/chain_agg_verify") / job_id / "onchain_verify_nonrec" / "nonrecursive_summary.json", "r", encoding="utf-8"))
        prove_s = parse_prove_seconds(Path(ccase["log_file"]))
        rows.append({
            "clients": n,
            "final_proxy_acc_pct": round(float(fsum["final_proxy_acc"]) * 100.0, 2),
            "best_proxy_acc_pct": round(float(fsum["best_proxy_acc"]) * 100.0, 2),
            "recursive_gas": int(verify["gas_used"]),
            "recursive_calldata_bytes": int(verify["calldata_bytes"]),
            "recursive_verify_tx_ms": int(verify["verify_tx_ms"]),
            "avg_prove_per_client_s": round((prove_s / n) if prove_s else 0.0, 2),
            "nonrec_total_gas": int(nonrec["gas_used_sum"]),
            "nonrec_total_calldata_bytes": int(nonrec["calldata_bytes_sum"]),
            "nonrec_total_verify_tx_ms": int(nonrec["verify_tx_ms_sum"]),
            "gas_ratio_vs_recursive": round(int(nonrec["gas_used_sum"]) / int(verify["gas_used"]), 2),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-suite-dir", required=True)
    ap.add_argument("--extra-suite-dir", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    rows = collect_rows(Path(args.base_suite_dir), Path(args.extra_suite_dir))
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    with out_md.open("w", encoding="utf-8") as f:
        f.write("# Maternal Health scalability 4/8/16/32/50 summary\n\n")
        cols = list(rows[0].keys())
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for row in rows:
            f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")
    print(out_md)


if __name__ == "__main__":
    raise SystemExit(main())
