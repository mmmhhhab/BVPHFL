#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def wei_to_eth_str(v: int) -> str:
    return f"{(v / 10**18):.10f}"


def recursive_row(case_dir: Path, clients: int, job_id: str):
    chain_root = Path("results") / "chain_agg_verify" / job_id
    vr = load_json(chain_root / "onchain_verify" / "round_0000" / "verify_result.json")
    root_proof = load_json(chain_root / "rust_proofs" / "round_0000_recursive_root.aggregate.json.root.proof.json")

    deploy_gas = int(vr.get("deploy_gas_used") or 0)
    verify_gas = int(vr.get("gas_used") or 0)
    deploy_fee = int(vr.get("deploy_fee_wei") or 0)
    verify_fee = int(vr.get("fee_wei") or 0)
    row = {
        "clients": clients,
        "mode": "recursive_root",
        "job_id": job_id,
        "network": vr.get("network_name") or "",
        "chain_id": int(vr.get("chain_id") or 0),
        "proof_count": 1,
        "proof_bytes": len(root_proof.get("proof_hex", "")) // 2,
        "calldata_bytes": int(vr.get("calldata_bytes") or 0),
        "deploy_gas_used": deploy_gas,
        "verify_gas_used": verify_gas,
        "total_gas_used": deploy_gas + verify_gas,
        "deploy_fee_eth": wei_to_eth_str(deploy_fee),
        "verify_fee_eth": wei_to_eth_str(verify_fee),
        "total_fee_eth": wei_to_eth_str(deploy_fee + verify_fee),
        "deploy_ms": int(vr.get("deploy_ms") or 0),
        "verify_tx_ms": int(vr.get("verify_tx_ms") or 0),
        "static_call_ms": int(vr.get("static_call_ms") or 0),
    }
    return row


def nonrecursive_row(case_dir: Path, clients: int, job_id: str):
    chain_root = Path("results") / "chain_agg_verify" / job_id
    sm = load_json(chain_root / "onchain_verify_nonrec" / "nonrecursive_summary.json")
    deploy_gas = int(sm.get("deploy_gas_used_sum") or 0)
    verify_gas = int(sm.get("gas_used_sum") or 0)
    deploy_fee = int(sm.get("deploy_fee_wei_sum") or 0)
    verify_fee = int(sm.get("fee_wei_sum") or 0)
    chain_id = 0
    network = sm.get("network") or ""
    for rec in sm.get("records", []):
        if int(rec.get("chain_id") or 0):
            chain_id = int(rec["chain_id"])
        if rec.get("network_name"):
            network = rec["network_name"]
        if chain_id and network:
            break
    return {
        "clients": clients,
        "mode": "nonrecursive_stage_sum",
        "job_id": job_id,
        "network": network,
        "chain_id": chain_id,
        "proof_count": int(sm.get("proof_count") or 0),
        "proof_bytes": int(sm.get("proof_bytes_sum") or 0),
        "calldata_bytes": int(sm.get("calldata_bytes_sum") or 0),
        "deploy_gas_used": deploy_gas,
        "verify_gas_used": verify_gas,
        "total_gas_used": deploy_gas + verify_gas,
        "deploy_fee_eth": wei_to_eth_str(deploy_fee),
        "verify_fee_eth": wei_to_eth_str(verify_fee),
        "total_fee_eth": wei_to_eth_str(deploy_fee + verify_fee),
        "deploy_ms": int(sm.get("deploy_ms_sum") or 0),
        "verify_tx_ms": int(sm.get("verify_tx_ms_sum") or 0),
        "static_call_ms": "",
    }


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_md(path: Path, rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8") as f:
        f.write("# Sepolia on-chain strict compare\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for row in rows:
            f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")
        f.write("\n")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: summarize_sepolia_onchain_strict_compare.py <out_dir>", file=sys.stderr)
        return 2
    out_dir = Path(sys.argv[1]).resolve()
    manifest = out_dir / "manifests" / "chain_cases.csv"
    if not manifest.exists():
        raise SystemExit(f"manifest not found: {manifest}")

    rows = []
    with manifest.open("r", encoding="utf-8", newline="") as f:
        for rec in csv.DictReader(f):
            if str(rec.get("rc", "")).strip() != "0":
                continue
            clients = int(rec["n_clients"])
            job_id = rec["job_id"]
            rows.append(recursive_row(out_dir, clients, job_id))
            rows.append(nonrecursive_row(out_dir, clients, job_id))

    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    write_csv(summary_dir / "sepolia_onchain_strict_compare.csv", rows)
    write_md(summary_dir / "sepolia_onchain_strict_compare.md", rows)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
