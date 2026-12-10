#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List


def rpc_ready(host: str = "127.0.0.1", port: int = 8545, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_rpc(blockchain_dir: Path, log_path: Path) -> subprocess.Popen | None:
    if rpc_ready():
        return None
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as fp:
        proc = subprocess.Popen(
            ["npx", "hardhat", "node"],
            cwd=str(blockchain_dir),
            stdout=fp,
            stderr=subprocess.STDOUT,
        )
    for _ in range(60):
        if rpc_ready():
            return proc
        time.sleep(1)
    raise RuntimeError(f"Hardhat RPC 未就绪: {log_path}")


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_stage_proofs(rust_dir: Path) -> List[Path]:
    return sorted(
        p for p in rust_dir.glob("round_0_client_*_training_witness_stage*.proof")
        if p.is_file()
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--limit", type=int, default=0, help="仅处理前 N 个 stage proof；0 表示全部")
    ap.add_argument("--network", default=os.environ.get("HARDHAT_NETWORK", "localhost"))
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    result_dir = root / "results" / "chain_agg_verify" / args.job_id
    rust_dir = result_dir / "rust_proofs"
    onchain_dir = result_dir / "onchain_verify_nonrec"
    proxyzk_bin = root / "model" / "target" / "release-no-lto" / "proxyzk"
    if not proxyzk_bin.exists():
        fallback = root / "model" / "target" / "release" / "proxyzk"
        if fallback.exists():
            proxyzk_bin = fallback
    blockchain_dir = root / "blockchain"
    verify_js = blockchain_dir / "scripts" / "verify_agg_root.js"

    if not rust_dir.exists():
        raise SystemExit(f"rust_proofs 不存在: {rust_dir}")
    if not proxyzk_bin.exists():
        raise SystemExit(f"proxyzk(onchain) 二进制不存在: {proxyzk_bin}")
    if not verify_js.exists():
        raise SystemExit(f"verify_agg_root.js 不存在: {verify_js}")

    stage_proofs = find_stage_proofs(rust_dir)
    if args.limit > 0:
        stage_proofs = stage_proofs[: args.limit]
    if not stage_proofs:
        raise SystemExit(f"未找到 stage proof: {rust_dir}")

    network = str(args.network or "localhost").strip()
    need_local_rpc = network in {"localhost", "anvil", "hardhat"}
    proc = ensure_rpc(blockchain_dir, result_dir / "hardhat_node_nonrec.log") if need_local_rpc else None
    try:
        records = []
        for proof_path in stage_proofs:
            stem = proof_path.stem
            out_dir = onchain_dir / stem
            out_dir.mkdir(parents=True, exist_ok=True)
            bundle_path = out_dir / "onchain_bundle.json"
            result_json = out_dir / "verify_result.json"

            if not result_json.exists():
                subprocess.run(
                    [
                        str(proxyzk_bin),
                        "export-proof-onchain-evm",
                        "--proof",
                        str(proof_path),
                        "--out-dir",
                        str(out_dir),
                    ],
                    cwd=str(root),
                    check=True,
                )
                env = os.environ.copy()
                env["HARDHAT_NETWORK"] = network
                env["HALO2_EVM_SAFE_VERIFIER"] = "1"
                env["ONCHAIN_BUNDLE_PATH"] = str(bundle_path)
                env["ONCHAIN_VERIFY_RESULT_JSON"] = str(result_json)
                env["ONCHAIN_VERIFY_MODE"] = "both"
                subprocess.run(
                    ["node", "scripts/verify_agg_root.js"],
                    cwd=str(blockchain_dir),
                    env=env,
                    check=True,
                )

            vr = load_json(result_json)
            bundle = load_json(bundle_path)
            records.append(
                {
                    "proof": str(proof_path),
                    "bundle": str(bundle_path),
                    "result": str(result_json),
                    "deploy_gas_used": int(vr["deploy_gas_used"]) if vr.get("deploy_gas_used") else 0,
                    "deploy_fee_wei": int(vr["deploy_fee_wei"]) if vr.get("deploy_fee_wei") else 0,
                    "deploy_ms": int(vr["deploy_ms"]) if vr.get("deploy_ms") else 0,
                    "gas_used": int(vr["gas_used"]) if vr.get("gas_used") else 0,
                    "fee_wei": int(vr["fee_wei"]) if vr.get("fee_wei") else 0,
                    "calldata_bytes": int(vr["calldata_bytes"]) if vr.get("calldata_bytes") else 0,
                    "verify_tx_ms": int(vr["verify_tx_ms"]) if vr.get("verify_tx_ms") else 0,
                    "chain_id": int(vr["chain_id"]) if vr.get("chain_id") else 0,
                    "network_name": vr.get("network_name") or network,
                    "proof_bytes": len(bundle.get("proof_hex", "")) // 2,
                }
            )

        summary = {
            "job_id": args.job_id,
            "network": network,
            "proof_count": len(records),
            "deploy_gas_used_sum": sum(r["deploy_gas_used"] for r in records),
            "deploy_fee_wei_sum": sum(r["deploy_fee_wei"] for r in records),
            "deploy_ms_sum": sum(r["deploy_ms"] for r in records),
            "gas_used_sum": sum(r["gas_used"] for r in records),
            "fee_wei_sum": sum(r["fee_wei"] for r in records),
            "calldata_bytes_sum": sum(r["calldata_bytes"] for r in records),
            "verify_tx_ms_sum": sum(r["verify_tx_ms"] for r in records),
            "proof_bytes_sum": sum(r["proof_bytes"] for r in records),
            "records": records,
        }
        out_path = onchain_dir / "nonrecursive_summary.json"
        out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
