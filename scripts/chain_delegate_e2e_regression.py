#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
小规模端到端回归：
1) 启动多客户端 chain 模式训练（默认 1 轮）
2) 自动运行 delegate_prover_worker 生成验真回执
3) 校验“先验真，再平均梯度”的关键链路
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_mpi_launcher() -> str:
    for name in ("mpirun", "mpiexec"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise RuntimeError("未找到 mpirun/mpiexec，请先安装 MPI 运行时。")


def parse_round_receipts(payload: Dict[str, Any], round_idx: int) -> Dict[int, bool]:
    key_candidates = (f"round_{round_idx}", str(round_idx))
    rounds_obj = payload.get("rounds")
    if isinstance(rounds_obj, dict):
        for key in key_candidates:
            row = rounds_obj.get(key)
            if isinstance(row, dict):
                return {
                    int(cid): bool(info.get("verified", info.get("ok", info.get("passed", False))))
                    if isinstance(info, dict)
                    else bool(info)
                    for cid, info in row.items()
                }
    for key in key_candidates:
        row = payload.get(key)
        if isinstance(row, dict):
            return {
                int(cid): bool(info.get("verified", info.get("ok", info.get("passed", False))))
                if isinstance(info, dict)
                else bool(info)
                for cid, info in row.items()
            }
    return {}


def wait_for_delegate_requests(
    payload_dir: Path,
    job_id: str,
    round_idx: int,
    expected_clients: int,
    timeout_s: float,
    poll_s: float,
    stop_event: threading.Event,
) -> List[Path]:
    req_dir = payload_dir / f"delegate_requests_{job_id}" / f"round_{round_idx:04d}"
    deadline = time.time() + max(timeout_s, 1.0)
    while time.time() < deadline:
        if stop_event.is_set():
            return []
        files = sorted(req_dir.glob("client_*.json")) if req_dir.exists() else []
        if len(files) >= expected_clients:
            return files
        time.sleep(max(0.05, poll_s))
    raise TimeoutError(
        f"等待 delegate 请求超时: round={round_idx}, got<{expected_clients}, dir={req_dir}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="chain + delegate worker 端到端回归脚本")
    parser.add_argument("--project-root", type=str, default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--n-clients", type=int, default=2)
    parser.add_argument("--n-rounds", type=int, default=1)
    parser.add_argument("--n-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-client-data", type=int, default=64)
    parser.add_argument("--dataset", type=str, default="mnist")
    parser.add_argument("--private-model", type=str, default="mlp")
    parser.add_argument("--proxy-model", type=str, default="mlp")
    parser.add_argument("--job-id", type=str, default="")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--poll-interval", type=float, default=0.2)
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument("--verify-proof", action="store_true")
    args = parser.parse_args()

    project_root = Path(args.project_root).resolve()
    if not (project_root / "run_exp.py").exists():
        raise FileNotFoundError(f"project-root 不正确，未找到 run_exp.py: {project_root}")

    ts = int(time.time())
    job_id = args.job_id.strip() or f"chain_delegate_reg_{ts}"
    payload_dir = project_root / "chain_payloads" / job_id
    result_dir = project_root / "results" / "chain_delegate_regression" / job_id
    receipts_path = payload_dir / f"verify_receipts_{job_id}.json"
    launcher = find_mpi_launcher()

    if payload_dir.exists():
        shutil.rmtree(payload_dir)
    if result_dir.exists():
        shutil.rmtree(result_dir)
    payload_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    stop_event = threading.Event()
    worker_state: Dict[str, Any] = {"rc": None, "stdout": "", "stderr": "", "error": ""}

    def worker_thread() -> None:
        try:
            wait_for_delegate_requests(
                payload_dir=payload_dir,
                job_id=job_id,
                round_idx=0,
                expected_clients=args.n_clients,
                timeout_s=args.timeout,
                poll_s=args.poll_interval,
                stop_event=stop_event,
            )
            cmd = [
                sys.executable,
                "scripts/delegate_prover_worker.py",
                "--payload-dir",
                str(payload_dir),
                "--job-id",
                job_id,
                "--round",
                "0",
                "--receipts-out",
                str(receipts_path),
                "--strict",
            ]
            if args.verify_proof:
                cmd.append("--verify-proof")
            proc = subprocess.run(
                cmd,
                cwd=str(project_root),
                capture_output=True,
                text=True,
                check=False,
            )
            worker_state["rc"] = proc.returncode
            worker_state["stdout"] = proc.stdout
            worker_state["stderr"] = proc.stderr
        except Exception as exc:  # pragma: no cover - best effort logging
            worker_state["error"] = str(exc)
            worker_state["rc"] = -1

    worker = threading.Thread(target=worker_thread, daemon=True)
    worker.start()

    train_cmd = [
        launcher,
        "-np",
        str(args.n_clients),
        sys.executable,
        "run_exp.py",
        "--comm_backend",
        "chain",
        "--job_id",
        job_id,
        "--payload_dir",
        str(payload_dir),
        "--result_path",
        str(result_dir),
        "--zk_proof_dir",
        str(result_dir / "proof"),
        "--dataset",
        args.dataset,
        "--algorithm",
        "ProxyFL",
        "--partition_type",
        "iid",
        "--private_model_type",
        args.private_model,
        "--proxy_model_type",
        args.proxy_model,
        "--optimizer",
        "sgd",
        "--optimizer_type",
        "sgd",
        "--n_clients",
        str(args.n_clients),
        "--n_rounds",
        str(args.n_rounds),
        "--n_epochs",
        str(args.n_epochs),
        "--batch_size",
        str(args.batch_size),
        "--n_client_data",
        str(args.n_client_data),
        "--chain_use_ipfs",
        "0",
        "--encrypt_payloads",
        "0",
        "--chain_require_zk_verify",
        "1",
        "--chain_verify_receipts",
        str(receipts_path),
        "--chain_gradient_timeout",
        str(args.timeout),
        "--chain_gradient_poll_interval",
        str(args.poll_interval),
        "--chain_min_verified_clients",
        str(args.n_clients),
    ]

    print(f"[regression] start training job={job_id}")
    train_env = dict(os.environ)
    train_env.setdefault("PROXYZK_PATCH_INPUTS", "0")
    train_env.setdefault("PROXYZK_ENABLE_PATCH_INPUTS", "0")
    train_env.setdefault("AUTO_PATCH_INFERENCE", "0")
    proc = subprocess.run(
        train_cmd,
        cwd=str(project_root),
        env=train_env,
        capture_output=True,
        text=True,
        check=False,
    )
    stop_event.set()
    worker.join(timeout=10.0)

    train_stdout = result_dir / "train_stdout.log"
    train_stderr = result_dir / "train_stderr.log"
    train_stdout.write_text(proc.stdout or "", encoding="utf-8")
    train_stderr.write_text(proc.stderr or "", encoding="utf-8")

    if proc.returncode != 0:
        raise RuntimeError(
            "训练流程失败。\n"
            f"exit={proc.returncode}\n"
            f"stdout: {train_stdout}\n"
            f"stderr: {train_stderr}"
        )
    if worker_state.get("rc") not in (0, None):
        raise RuntimeError(
            "delegate worker 失败。\n"
            f"rc={worker_state.get('rc')}\n"
            f"error={worker_state.get('error')}\n"
            f"stdout={worker_state.get('stdout')}\n"
            f"stderr={worker_state.get('stderr')}"
        )

    if not receipts_path.exists():
        raise FileNotFoundError(f"未生成验真回执: {receipts_path}")
    receipts = load_json(receipts_path)
    round_receipts = parse_round_receipts(receipts, 0)
    if len(round_receipts) < args.n_clients:
        raise AssertionError(
            f"round_0 回执数量不足: {len(round_receipts)}/{args.n_clients}"
        )
    bad_clients = sorted(cid for cid, ok in round_receipts.items() if not ok)
    if bad_clients:
        raise AssertionError(f"存在未通过验真的客户端: {bad_clients}")

    grad_root = payload_dir / f"gradient_broadcast_{job_id}"
    round_dir = grad_root / "round_0000"
    avg_path = grad_root / "average_round_0000.json"
    if not round_dir.exists():
        raise FileNotFoundError(f"未找到梯度广播目录: {round_dir}")
    if not avg_path.exists():
        raise FileNotFoundError(f"未找到平均梯度文件: {avg_path}")

    payloads: Dict[int, Dict[str, Any]] = {}
    for path in sorted(round_dir.glob("client_*.json")):
        item = load_json(path)
        cid = int(item.get("client_id", -1))
        if cid >= 0 and round_receipts.get(cid, False):
            payloads[cid] = item
    if len(payloads) < args.n_clients:
        raise AssertionError(
            f"已验真梯度广播不足: {len(payloads)}/{args.n_clients}"
        )

    first = next(iter(payloads.values()))
    grad_len = len(first.get("gradients", []))
    summed = [0.0] * grad_len
    for item in payloads.values():
        grads = [float(v) for v in item.get("gradients", [])]
        if len(grads) != grad_len:
            raise AssertionError("不同客户端梯度长度不一致")
        for idx, value in enumerate(grads):
            summed[idx] += value
    expected_avg = [value / len(payloads) for value in summed]

    avg_payload = load_json(avg_path)
    avg_grad = [float(v) for v in avg_payload.get("gradients", [])]
    if len(avg_grad) != grad_len:
        raise AssertionError("平均梯度长度与广播梯度不一致")
    max_diff = max(abs(a - b) for a, b in zip(avg_grad, expected_avg)) if avg_grad else 0.0
    if max_diff > 1e-9:
        raise AssertionError(f"平均梯度数值不匹配，max_diff={max_diff}")

    verified_clients = sorted(int(v) for v in avg_payload.get("verified_clients", []))
    expected_clients = sorted(payloads.keys())
    if verified_clients != expected_clients:
        raise AssertionError(
            f"average verified_clients 不匹配: got={verified_clients}, expected={expected_clients}"
        )

    if avg_path.stat().st_mtime + 1e-6 < receipts_path.stat().st_mtime:
        raise AssertionError("平均梯度文件时间早于验真回执，顺序异常")

    logs = sorted(result_dir.rglob("client_*.log"))
    if len(logs) < args.n_clients:
        raise AssertionError(f"客户端日志数量不足: {len(logs)}/{args.n_clients}")
    for log_path in logs[:args.n_clients]:
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        if "[ChainGrad] 应用平均梯度完成" not in text:
            raise AssertionError(f"日志缺少平均梯度应用记录: {log_path}")

    if args.n_rounds > 1:
        next_round_dir = grad_root / "round_0001"
        next_payloads = sorted(next_round_dir.glob("client_*.json")) if next_round_dir.exists() else []
        if len(next_payloads) < args.n_clients:
            raise AssertionError(
                f"未检测到进入下一轮后的梯度广播: {next_round_dir} ({len(next_payloads)}/{args.n_clients})"
            )

    summary = {
        "status": "ok",
        "job_id": job_id,
        "payload_dir": str(payload_dir),
        "result_dir": str(result_dir),
        "receipts": str(receipts_path),
        "average_grad": str(avg_path),
        "verified_clients": verified_clients,
        "max_avg_diff": max_diff,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not args.keep_artifacts:
        shutil.rmtree(payload_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
