#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional


def parse_log(text: str) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "final_proxy_acc": None,
        "best_proxy_acc": None,
        "round_time_avg_s": None,
        "verify_total_avg_ms": None,
        "verify_pure_avg_ms": None,
        "verify_samples": None,
    }
    f = [float(x) for x in re.findall(r"最终代理模型平均准确率: ([0-9.]+)", text)]
    b = [float(x) for x in re.findall(r"全局最佳代理模型准确率: ([0-9.]+)", text)]
    rounds = re.findall(r"\[Round (\d+)\] 完成，耗时: ([0-9.]+)s", text)
    round_map = {int(r): float(t) for r, t in rounds}

    v_tot: List[float] = []
    v_pure: List[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("{") and '"event":"verify_proof"' in line):
            continue
        try:
            o = json.loads(line)
        except Exception:
            continue
        p = float(o.get("params_load_ms", 0.0) or 0.0)
        vk = float(o.get("vk_ms", 0.0) or 0.0)
        v = float(o.get("verify_ms", 0.0) or 0.0)
        v_tot.append(p + vk + v)
        v_pure.append(v)

    if f:
        out["final_proxy_acc"] = f[-1]
    if b:
        out["best_proxy_acc"] = b[-1]
    if round_map:
        out["round_time_avg_s"] = sum(round_map.values()) / len(round_map)
    if v_tot:
        out["verify_total_avg_ms"] = sum(v_tot) / len(v_tot)
        out["verify_pure_avg_ms"] = sum(v_pure) / len(v_pure)
        out["verify_samples"] = float(len(v_tot))
    return out


def parse_train_stderr(path: Path) -> Dict[str, Optional[float]]:
    if not path.exists():
        return {
            "final_proxy_acc": None,
            "best_proxy_acc": None,
            "round_time_avg_s": None,
            "verify_total_avg_ms": None,
            "verify_pure_avg_ms": None,
            "verify_samples": None,
        }
    txt = path.read_text(encoding="utf-8", errors="ignore")
    out = parse_log(txt)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    if not log_dir.exists():
        raise SystemExit(f"log dir not found: {log_dir}")

    rows = []
    for fp in sorted(log_dir.glob("*.log")):
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        m = parse_log(txt)
        if m["final_proxy_acc"] is None:
            job = None
            jm = re.search(r"JOB_ID=([A-Za-z0-9_\\-]+)", txt)
            if jm:
                job = jm.group(1)
            if job:
                ts = parse_train_stderr(Path("results/chain_agg_verify") / job / "train_stderr.log")
                for k in ("final_proxy_acc", "best_proxy_acc", "round_time_avg_s"):
                    if m[k] is None and ts[k] is not None:
                        m[k] = ts[k]
        rows.append(
            {
                "log_file": str(fp),
                "name": fp.stem,
                "final_proxy_acc": "" if m["final_proxy_acc"] is None else f"{m['final_proxy_acc']:.4f}",
                "best_proxy_acc": "" if m["best_proxy_acc"] is None else f"{m['best_proxy_acc']:.4f}",
                "round_time_avg_s": "" if m["round_time_avg_s"] is None else f"{m['round_time_avg_s']:.2f}",
                "verify_total_avg_ms": "" if m["verify_total_avg_ms"] is None else f"{m['verify_total_avg_ms']:.2f}",
                "verify_pure_avg_ms": "" if m["verify_pure_avg_ms"] is None else f"{m['verify_pure_avg_ms']:.2f}",
                "verify_samples": "" if m["verify_samples"] is None else str(int(m["verify_samples"])),
            }
        )

    if not rows:
        raise SystemExit("no .log files found")

    csv_path = log_dir / "summary_logs.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"[ok] {csv_path}")
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
