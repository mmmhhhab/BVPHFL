#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def _to_float(v, default=None):
    try:
        return float(v)
    except Exception:
        return default


def parse_receipts(receipts_path: Path, malicious_clients: Iterable[int]) -> Dict[str, float]:
    mal_set = set(int(x) for x in malicious_clients)
    out = {
        "total_updates": 0,
        "total_malicious_updates": 0,
        "total_benign_updates": 0,
        "rejected_malicious_updates": 0,
        "accepted_malicious_updates": 0,
        "rejected_benign_updates": 0,
    }
    if not receipts_path.exists():
        return out

    root = json.loads(receipts_path.read_text(encoding="utf-8"))
    rounds = root.get("rounds", {})
    if not isinstance(rounds, dict):
        return out

    for _, row in rounds.items():
        if not isinstance(row, dict):
            continue
        for cid_raw, info in row.items():
            try:
                cid = int(cid_raw)
            except Exception:
                continue
            verified = bool(info.get("verified", False)) if isinstance(info, dict) else bool(info)
            out["total_updates"] += 1
            if cid in mal_set:
                out["total_malicious_updates"] += 1
                if verified:
                    out["accepted_malicious_updates"] += 1
                else:
                    out["rejected_malicious_updates"] += 1
            else:
                out["total_benign_updates"] += 1
                if not verified:
                    out["rejected_benign_updates"] += 1

    tm = out["total_malicious_updates"]
    tb = out["total_benign_updates"]
    out["malicious_reject_rate"] = (out["rejected_malicious_updates"] / tm) if tm > 0 else 0.0
    out["false_accept_rate"] = (out["accepted_malicious_updates"] / tm) if tm > 0 else 0.0
    out["false_reject_rate"] = (out["rejected_benign_updates"] / tb) if tb > 0 else 0.0
    return out


def parse_summary_csv(path: Path) -> Tuple[float, float]:
    if not path.exists():
        return (None, None)
    final_proxy = None
    best_proxy = None
    with path.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            if str(row.get("client", "")).strip().upper() == "ALL":
                final_proxy = _to_float(row.get("final_proxy_acc"), final_proxy)
                best_proxy = _to_float(row.get("best_proxy_acc"), best_proxy)
    return (final_proxy, best_proxy)


def parse_round_metrics(path: Path) -> Tuple[float, int]:
    """返回 (final_proxy_acc_avg, conv_round_90pct_final)."""
    if not path.exists():
        return (None, None)
    by_round: Dict[int, List[float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            r = row.get("round")
            p = _to_float(row.get("proxy_acc"), None)
            if p is None:
                continue
            try:
                ridx = int(r)
            except Exception:
                continue
            by_round.setdefault(ridx, []).append(float(p))
    if not by_round:
        return (None, None)
    rounds = sorted(by_round.keys())
    avg_curve = [(r, sum(by_round[r]) / len(by_round[r])) for r in rounds if by_round[r]]
    if not avg_curve:
        return (None, None)
    final_acc = avg_curve[-1][1]
    thr = 0.9 * final_acc
    conv_round = avg_curve[-1][0]
    for r, v in avg_curve:
        if v >= thr:
            conv_round = r
            break
    return (final_acc, conv_round)


def parse_round_latency(train_stderr: Path) -> float:
    if not train_stderr.exists():
        return None
    txt = train_stderr.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"\[Round (\d+)\] 完成，耗时: ([0-9.]+)s", txt)
    if not matches:
        return None
    round_map: Dict[int, float] = {}
    for r, t in matches:
        ridx = int(r)
        if ridx not in round_map:
            round_map[ridx] = float(t)
    return sum(round_map.values()) / len(round_map) if round_map else None


def parse_aggregation_latency(comm_csv: Path) -> float:
    if not comm_csv.exists():
        return None
    vals: List[float] = []
    with comm_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            v = _to_float(row.get("comm_time_sec"), None)
            if v is not None:
                vals.append(float(v))
    if not vals:
        return None
    return sum(vals) / len(vals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--receipts", required=True)
    ap.add_argument("--train-stderr", required=True)
    ap.add_argument("--summary-csv", required=True)
    ap.add_argument("--round-csv", required=True)
    ap.add_argument("--comm-csv", required=True)
    ap.add_argument("--malicious-clients", required=True, help='JSON list, e.g. "[0,1]"')
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    mal_clients = json.loads(args.malicious_clients)

    sec = parse_receipts(Path(args.receipts), mal_clients)
    final_proxy_from_summary, best_proxy = parse_summary_csv(Path(args.summary_csv))
    final_proxy_from_round, conv_round = parse_round_metrics(Path(args.round_csv))
    avg_round_latency = parse_round_latency(Path(args.train_stderr))
    avg_agg_latency = parse_aggregation_latency(Path(args.comm_csv))

    final_proxy = final_proxy_from_summary if final_proxy_from_summary is not None else final_proxy_from_round

    out = {
        "job_id": args.job_id,
        "final_test_accuracy": final_proxy,
        "best_test_accuracy": best_proxy,
        "convergence_round_90pct_final": conv_round,
        "avg_round_latency_s": avg_round_latency,
        "avg_aggregation_latency_s": avg_agg_latency,
        **sec,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

