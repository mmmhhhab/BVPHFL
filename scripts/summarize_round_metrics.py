#!/usr/bin/env python3
"""汇总指定轮次的训练指标（私有/代理准确率、隐私预算、轮耗时）。"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional


def _parse_round_list(raw: str) -> List[int]:
    out: List[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value <= 0:
            raise ValueError(f"轮次必须 > 0，收到: {value}")
        out.append(value)
    if not out:
        raise ValueError("rounds 为空")
    return out


def _stat(values: Dict[int, float]) -> Optional[Dict[str, float]]:
    if not values:
        return None
    vals = list(values.values())
    return {
        "n": float(len(vals)),
        "avg": sum(vals) / len(vals),
        "min": min(vals),
        "max": max(vals),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="汇总指定轮次训练指标")
    parser.add_argument("--job-id", required=True, help="实验 JOB_ID")
    parser.add_argument(
        "--result-root",
        default="results/chain_agg_verify",
        help="结果根目录（默认: results/chain_agg_verify）",
    )
    parser.add_argument(
        "--rounds",
        default="50,100,150,200",
        help="要汇总的轮次（从1开始，逗号分隔）",
    )
    args = parser.parse_args()

    rounds_human = _parse_round_list(args.rounds)
    base = Path(args.result_root) / args.job_id
    log_path = base / "train_stderr.log"
    if not log_path.exists():
        raise SystemExit(f"找不到日志: {log_path}")

    priv: Dict[int, Dict[int, float]] = {}
    proxy: Dict[int, Dict[int, float]] = {}
    eps: Dict[int, Dict[int, float]] = {}
    dur: Dict[int, Dict[int, float]] = {}

    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.search(r"ClientLogger_(\d+).*\[Round (\d+)\] 私有模型准确率: ([0-9.]+)", line)
        if m:
            c, r, v = int(m.group(1)), int(m.group(2)), float(m.group(3))
            priv.setdefault(r, {})[c] = v
        m = re.search(r"ClientLogger_(\d+).*\[Round (\d+)\] 代理模型准确率: ([0-9.]+)", line)
        if m:
            c, r, v = int(m.group(1)), int(m.group(2)), float(m.group(3))
            proxy.setdefault(r, {})[c] = v
        m = re.search(r"ClientLogger_(\d+).*\[Round (\d+)\] 隐私预算: ε=([0-9.]+)", line)
        if m:
            c, r, v = int(m.group(1)), int(m.group(2)), float(m.group(3))
            eps.setdefault(r, {})[c] = v
        m = re.search(r"ClientLogger_(\d+).*\[Round (\d+)\] 完成，耗时: ([0-9.]+)s", line)
        if m:
            c, r, v = int(m.group(1)), int(m.group(2)), float(m.group(3))
            dur.setdefault(r, {})[c] = v

    out_csv = base / "round_summary_50_100_150_200.csv"
    out_md = base / "round_summary_50_100_150_200.md"

    rows = []
    for rh in rounds_human:
        r = rh - 1
        row = {
            "round": rh,
            "private_acc_avg": "",
            "private_acc_min": "",
            "private_acc_max": "",
            "proxy_acc_avg": "",
            "proxy_acc_min": "",
            "proxy_acc_max": "",
            "epsilon_avg": "",
            "round_time_s_avg": "",
            "n_clients": "",
        }
        s_priv = _stat(priv.get(r, {}))
        s_proxy = _stat(proxy.get(r, {}))
        s_eps = _stat(eps.get(r, {}))
        s_dur = _stat(dur.get(r, {}))
        if s_priv:
            row["private_acc_avg"] = f"{s_priv['avg']:.4f}"
            row["private_acc_min"] = f"{s_priv['min']:.4f}"
            row["private_acc_max"] = f"{s_priv['max']:.4f}"
            row["n_clients"] = str(int(s_priv["n"]))
        if s_proxy:
            row["proxy_acc_avg"] = f"{s_proxy['avg']:.4f}"
            row["proxy_acc_min"] = f"{s_proxy['min']:.4f}"
            row["proxy_acc_max"] = f"{s_proxy['max']:.4f}"
        if s_eps:
            row["epsilon_avg"] = f"{s_eps['avg']:.4f}"
        if s_dur:
            row["round_time_s_avg"] = f"{s_dur['avg']:.2f}"
        rows.append(row)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "round",
                "n_clients",
                "private_acc_avg",
                "private_acc_min",
                "private_acc_max",
                "proxy_acc_avg",
                "proxy_acc_min",
                "proxy_acc_max",
                "epsilon_avg",
                "round_time_s_avg",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "| round | n_clients | private_acc_avg | private_acc_min | private_acc_max | proxy_acc_avg | proxy_acc_min | proxy_acc_max | epsilon_avg | round_time_s_avg |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        md_lines.append(
            "| {round} | {n_clients} | {private_acc_avg} | {private_acc_min} | {private_acc_max} | {proxy_acc_avg} | {proxy_acc_min} | {proxy_acc_max} | {epsilon_avg} | {round_time_s_avg} |".format(
                **row
            )
        )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[ok] CSV: {out_csv}")
    print(f"[ok] MD : {out_md}")
    print("\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

