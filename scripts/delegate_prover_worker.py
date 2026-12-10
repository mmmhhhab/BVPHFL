#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Delegate prover/validator helper.

职责：
1) 读取客户端提交的 delegate_request（可含签名）
2) 可选校验签名与 witness_hash
3) 可选调用 `proxyzk verify-proof` 校验证明
4) 写出 trainer 可消费的 verify_receipts JSON
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    from ecdsa import SECP256k1, VerifyingKey, util as ecdsa_util
except ImportError:
    SECP256k1 = None
    VerifyingKey = None
    ecdsa_util = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def canonical_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def verify_signature(statement: Dict[str, Any], signature: Dict[str, Any]) -> Tuple[bool, str]:
    if not signature:
        return False, "missing_signature"
    if VerifyingKey is None or SECP256k1 is None or ecdsa_util is None:
        return False, "ecdsa_not_installed"
    try:
        pubkey_hex = str(signature.get("pubkey_hex", "")).strip()
        sig_hex = str(signature.get("signature_hex", "")).strip()
        msg_hash_hex = str(signature.get("message_hash_hex", "")).strip()
        if not pubkey_hex or not sig_hex or not msg_hash_hex:
            return False, "invalid_signature_fields"
        digest = hashlib.sha256(canonical_bytes(statement)).hexdigest()
        if digest != msg_hash_hex.lower():
            return False, "message_hash_mismatch"
        vk = VerifyingKey.from_string(bytes.fromhex(pubkey_hex), curve=SECP256k1)
        ok = vk.verify_digest(
            bytes.fromhex(sig_hex),
            bytes.fromhex(msg_hash_hex),
            sigdecode=ecdsa_util.sigdecode_string,
        )
        return (bool(ok), "ok" if ok else "verify_failed")
    except Exception as exc:
        return False, f"signature_error:{exc}"


def verify_witness_hash(request: Dict[str, Any]) -> Tuple[bool, str]:
    statement = request.get("statement", {})
    expected = str(statement.get("witness_hash", "")).strip()
    witness_path = str(request.get("artifacts", {}).get("training_witness", "")).strip()
    if not expected or not witness_path:
        return False, "missing_witness_info"
    path = Path(witness_path)
    if not path.exists():
        return False, f"witness_not_found:{path}"
    actual = sha256_file(path)
    return (actual == expected, "ok" if actual == expected else f"witness_hash_mismatch:{actual}")


def verify_gradient_hash(request: Dict[str, Any]) -> Tuple[bool, str]:
    statement = request.get("statement", {})
    expected = str(statement.get("gradient_hash", "")).strip()
    gradient_path = str(request.get("artifacts", {}).get("gradients_path", "")).strip()
    if not expected or not gradient_path:
        return False, "missing_gradient_info"
    path = Path(gradient_path)
    if not path.exists():
        return False, f"gradient_not_found:{path}"
    actual = sha256_file(path)
    return (actual == expected, "ok" if actual == expected else f"gradient_hash_mismatch:{actual}")


def default_proof_path(proof_dir: Optional[Path], round_idx: int, client_id: int) -> Optional[Path]:
    if proof_dir is None:
        return None
    candidates = [
        # zk_run.sh 当前默认命名
        proof_dir / f"training_client{client_id}_round{round_idx}.proof",
        proof_dir / f"training_client{client_id}_round{round_idx}_training.proof",
        proof_dir / f"training_client{client_id}_round{round_idx}_training_enhanced.proof",
        # 历史/兼容命名
        proof_dir / f"round_{round_idx}_client_{client_id}.proof",
        proof_dir / f"round_{round_idx}_client_{client_id}_training.proof",
        proof_dir / f"round_{round_idx}_client_{client_id}_training_enhanced.proof",
    ]
    for p in candidates:
        if p.exists():
            return p
    patterns = [
        str(proof_dir / f"*round_{round_idx}_client_{client_id}*.proof"),
        str(proof_dir / f"*client{client_id}_round{round_idx}*.proof"),
    ]
    matched = []
    for pattern in patterns:
        matched.extend(glob.glob(pattern))
    matched = sorted(set(matched))
    return Path(matched[0]) if matched else None


def verify_proof(
    proxyzk_bin: str,
    proof_path: Path,
    artifacts: Optional[Dict[str, Any]] = None,
    strict_vk_hash: bool = False,
) -> Tuple[bool, str]:
    cmd = [proxyzk_bin, "verify-proof", "--proof", str(proof_path), "--metrics-json"]
    if strict_vk_hash:
        cmd.append("--strict-vk-hash")
    artifacts = artifacts or {}
    training_witness = str(artifacts.get("training_witness", "")).strip()
    quant_meta = str(artifacts.get("quant_meta", "")).strip()
    relu_table = str(artifacts.get("relu_table_meta", "")).strip()
    model_path = str(artifacts.get("model_path", "")).strip()
    if training_witness:
        cmd.extend(["--training-witness", training_witness])
    if quant_meta:
        cmd.extend(["--quant-meta", quant_meta])
    if relu_table:
        cmd.extend(["--lookup-meta", relu_table])
    if model_path:
        cmd.extend(["--model", model_path])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        return False, f"verify_cmd_error:{exc}"
    if proc.returncode == 0:
        return True, "ok"
    msg = proc.stderr.strip() or proc.stdout.strip() or f"exit={proc.returncode}"
    return False, f"verify_failed:{msg[:500]}"


def verify_round_root_proof(proxyzk_bin: str, root_proof_path: Path) -> Tuple[bool, str]:
    cmd = [proxyzk_bin, "verify-aggregation-root", "--proof", str(root_proof_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as exc:
        return False, f"verify_round_root_cmd_error:{exc}"
    if proc.returncode == 0:
        return True, "ok"
    msg = proc.stderr.strip() or proc.stdout.strip() or f"exit={proc.returncode}"
    return False, f"verify_round_root_failed:{msg[:500]}"


def load_round_requests(payload_dir: Path, job_id: str, round_idx: int) -> Dict[int, Dict[str, Any]]:
    req_dir = payload_dir / f"delegate_requests_{job_id}" / f"round_{round_idx:04d}"
    requests: Dict[int, Dict[str, Any]] = {}
    for p in sorted(req_dir.glob("client_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            cid = int(data.get("statement", {}).get("client_id", -1))
            if cid >= 0:
                requests[cid] = data
        except Exception:
            continue
    return requests


def load_round_root_included_clients(path: Optional[Path]) -> Optional[set[int]]:
    if path is None:
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        vals = raw.get("included_client_ids")
        if not isinstance(vals, list):
            return None
        return {int(v) for v in vals}
    except Exception:
        return None


def merge_receipts(receipts_path: Path, round_idx: int, round_payload: Dict[str, Any]) -> None:
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    if receipts_path.exists():
        try:
            root = json.loads(receipts_path.read_text(encoding="utf-8"))
        except Exception:
            root = {}
    else:
        root = {}
    rounds_obj = root.get("rounds")
    if not isinstance(rounds_obj, dict):
        rounds_obj = {}
        root["rounds"] = rounds_obj
    rounds_obj[f"round_{round_idx}"] = round_payload
    root["updated_at"] = int(time.time())
    receipts_path.write_text(json.dumps(root, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Delegate prover/validator worker")
    parser.add_argument("--payload-dir", type=str, default="chain_payloads")
    parser.add_argument("--job-id", type=str, required=True)
    parser.add_argument("--round", type=int, required=True, dest="round_idx")
    parser.add_argument("--receipts-out", type=str, default="")
    parser.add_argument("--proof-dir", type=str, default="")
    parser.add_argument("--proxyzk-bin", type=str, default="proxyzk")
    parser.add_argument("--verify-proof", action="store_true")
    parser.add_argument("--round-root-proof", type=str, default="")
    parser.add_argument("--round-root-included-clients", type=str, default="")
    parser.add_argument("--strict-vk-hash", action="store_true")
    parser.add_argument("--require-signature", action="store_true")
    parser.add_argument("--require-gradient-hash", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    payload_dir = Path(args.payload_dir)
    proof_dir = Path(args.proof_dir) if args.proof_dir else None
    receipts_path = (
        Path(args.receipts_out)
        if args.receipts_out
        else payload_dir / f"verify_receipts_{args.job_id}.json"
    )

    requests = load_round_requests(payload_dir, args.job_id, args.round_idx)
    if not requests:
        print(f"[delegate] no requests found for round={args.round_idx}", file=sys.stderr)
        return 1 if args.strict else 0

    round_root_path: Optional[Path] = None
    round_root_included_clients: Optional[set[int]] = None
    round_root_ok = True
    round_root_reason = "skipped"
    if args.verify_proof and args.round_root_proof:
        round_root_path = Path(args.round_root_proof)
        round_root_included_clients = load_round_root_included_clients(
            Path(args.round_root_included_clients)
        ) if args.round_root_included_clients else None
        if not round_root_path.exists():
            round_root_ok = False
            round_root_reason = f"round_root_not_found:{round_root_path}"
        else:
            round_root_ok, round_root_reason = verify_round_root_proof(
                args.proxyzk_bin, round_root_path
            )

    round_result: Dict[str, Any] = {}
    failed = 0
    for client_id, req in sorted(requests.items()):
        ok_witness, witness_reason = verify_witness_hash(req)
        if args.require_gradient_hash:
            ok_grad, grad_reason = verify_gradient_hash(req)
        else:
            ok_grad, grad_reason = (True, "skipped")
        sig_obj = req.get("signature")
        if sig_obj:
            ok_sig, sig_reason = verify_signature(req.get("statement", {}), sig_obj)
        else:
            ok_sig, sig_reason = (not args.require_signature), ("missing_signature" if args.require_signature else "skipped")

        proof_ok = True
        proof_reason = "skipped"
        proof_path: Optional[Path] = None
        if args.verify_proof:
            if round_root_path is not None:
                proof_path = round_root_path
                if round_root_included_clients is not None and client_id not in round_root_included_clients:
                    proof_ok, proof_reason = False, "client_not_in_round_root"
                else:
                    proof_ok, proof_reason = round_root_ok, round_root_reason
            else:
                proof_path = default_proof_path(proof_dir, args.round_idx, client_id)
                if proof_path is None:
                    proof_ok, proof_reason = False, "proof_not_found"
                else:
                    proof_ok, proof_reason = verify_proof(
                        args.proxyzk_bin,
                        proof_path,
                        req.get("artifacts") if isinstance(req, dict) else None,
                        strict_vk_hash=args.strict_vk_hash,
                    )

        verified = bool(ok_witness and ok_grad and ok_sig and proof_ok)
        if not verified:
            failed += 1
        round_result[str(client_id)] = {
            "verified": verified,
            "witness_check": {"ok": bool(ok_witness), "reason": witness_reason},
            "gradient_check": {"ok": bool(ok_grad), "reason": grad_reason},
            "signature_check": {"ok": bool(ok_sig), "reason": sig_reason},
            "proof_check": {
                "ok": bool(proof_ok),
                "reason": proof_reason,
                "proof_path": str(proof_path) if proof_path else None,
                "mode": "round_root" if round_root_path is not None else ("per_client" if args.verify_proof else "skipped"),
            },
        }

    merge_receipts(receipts_path, args.round_idx, round_result)
    print(
        f"[delegate] round={args.round_idx} processed={len(requests)} failed={failed} receipts={receipts_path}",
        file=sys.stderr,
    )
    return 1 if (failed > 0 and args.strict) else 0


if __name__ == "__main__":
    raise SystemExit(main())
