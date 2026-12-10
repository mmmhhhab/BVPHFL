#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional


def _extract_final_proxy_acc(text: str) -> Optional[float]:
    vals = [float(m.group(1)) for m in re.finditer(r"最终代理模型平均准确率: ([0-9.]+)", text)]
    return vals[-1] if vals else None


def _extract_round_time_avg(text: str) -> Optional[float]:
    vals = [float(m.group(1)) for m in re.finditer(r"\[Round \d+\] 完成，耗时: ([0-9.]+)s", text)]
    return (sum(vals) / len(vals)) if vals else None


def _extract_verify_stats(text: str) -> Dict[str, Optional[float]]:
    total_ms: List[float] = []
    pure_ms: List[float] = []
    for line in text.splitlines():
        line = line.strip()
        if not (line.startswith("{") and '"event":"verify_proof"' in line):
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        p = float(obj.get("params_load_ms", 0.0) or 0.0)
        vk = float(obj.get("vk_ms", 0.0) or 0.0)
        v = float(obj.get("verify_ms", 0.0) or 0.0)
        total_ms.append(p + vk + v)
        pure_ms.append(v)

    if not total_ms:
        return {"verify_total_avg_ms": None, "verify_pure_avg_ms": None, "verify_samples": None}

    return {
        "verify_total_avg_ms": sum(total_ms) / len(total_ms),
        "verify_pure_avg_ms": sum(pure_ms) / len(pure_ms),
        "verify_samples": float(len(total_ms)),
    }


def _extract_gas(text: str) -> Optional[float]:
    vals = [float(m.group(1)) for m in re.finditer(r'"gasUsed"\s*:\s*(\d+)', text)]
    return sum(vals) / len(vals) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    log_dir = Path(args.log_dir)
    groups = [
        ("group1_iotar_baseline", "IoT Activity Recognition", "baseline"),
        ("group2_iotar_chain", "IoT Activity Recognition", "chain+proof"),
        ("group3_casas_baseline", "CASAS", "baseline"),
        ("group4_casas_chain", "CASAS", "chain+proof"),
    ]

    rows: List[Dict[str, str]] = []
    for stem, ds, mode in groups:
        fp = log_dir / f"{stem}.log"
        if not fp.exists():
            continue
        text = fp.read_text(encoding="utf-8", errors="ignore")
        pa = _extract_final_proxy_acc(text)
        rt = _extract_round_time_avg(text)
        vs = _extract_verify_stats(text)
        gas = _extract_gas(text)

        rows.append(
            {
                "group": stem,
                "dataset": ds,
                "mode": mode,
                "final_proxy_acc": "" if pa is None else f"{pa:.4f}",
                "round_time_avg_s": "" if rt is None else f"{rt:.2f}",
                "verify_total_avg_ms": "" if vs["verify_total_avg_ms"] is None else f"{vs['verify_total_avg_ms']:.2f}",
                "verify_pure_avg_ms": "" if vs["verify_pure_avg_ms"] is None else f"{vs['verify_pure_avg_ms']:.2f}",
                "verify_samples": "" if vs["verify_samples"] is None else f"{int(vs['verify_samples'])}",
                "gas_used_avg": "" if gas is None else f"{gas:.2f}",
                "log_file": str(fp),
            }
        )

    if not rows:
        raise SystemExit("no logs found")

    csv_path = log_dir / "summary_4groups.csv"
    md_path = log_dir / "summary_4groups.md"

    fields = [
        "group", "dataset", "mode", "final_proxy_acc", "round_time_avg_s",
        "verify_total_avg_ms", "verify_pure_avg_ms", "verify_samples", "gas_used_avg", "log_file"
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    md = [
        "| group | dataset | mode | final_proxy_acc | round_time_avg_s | verify_total_avg_ms | verify_pure_avg_ms | verify_samples | gas_used_avg |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['group']} | {r['dataset']} | {r['mode']} | {r['final_proxy_acc']} | {r['round_time_avg_s']} | {r['verify_total_avg_ms']} | {r['verify_pure_avg_ms']} | {r['verify_samples']} | {r['gas_used_avg']} |"
        )
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"[ok] {csv_path}")
    print(f"[ok] {md_path}")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
