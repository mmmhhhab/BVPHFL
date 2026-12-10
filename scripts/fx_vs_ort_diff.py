#!/usr/bin/env python3
"""比较 FX witness 与 ORT witness 的层序列差异。"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Dict


def load_layers(path: Path) -> List[Dict]:
    data = json.loads(path.read_text())
    return data.get("layers", [])


def diff_layers(fx_layers: List[Dict], ort_layers: List[Dict], limit: int = 20):
    min_len = min(len(fx_layers), len(ort_layers))
    mismatches = []
    for idx in range(min_len):
        fx_layer = fx_layers[idx]
        ort_layer = ort_layers[idx]
        if fx_layer.get("type") != ort_layer.get("type"):
            mismatches.append((idx, fx_layer, ort_layer))
    extra_fx = fx_layers[min_len:]
    extra_ort = ort_layers[min_len:]
    return mismatches, extra_fx, extra_ort


def summarize_counts(layers: List[Dict]):
    counts = {}
    for layer in layers:
        counts[layer.get("type")] = counts.get(layer.get("type"), 0) + 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="FX witness vs ORT witness diff")
    parser.add_argument("--fx", required=True, type=Path, help="FX witness JSON")
    parser.add_argument("--ort", required=True, type=Path, help="ORT witness JSON")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    fx_layers = load_layers(args.fx)
    ort_layers = load_layers(args.ort)
    print(f"FX 层数: {len(fx_layers)}")
    print(f"ORT 层数: {len(ort_layers)}")

    mismatches, extra_fx, extra_ort = diff_layers(fx_layers, ort_layers, args.limit)
    exit_code = 0
    if mismatches:
        print(f"前 {min(len(mismatches), args.limit)} 条类型不一致:")
        for idx, fx_layer, ort_layer in mismatches[:args.limit]:
            print(f"  idx={idx}: FX {fx_layer['name']}({fx_layer['type']}) vs ORT {ort_layer['name']}({ort_layer['type']})")
        exit_code = 1
    else:
        print("层类型顺序一致。")

    if extra_fx:
        print(f"FX 比 ORT 多 {len(extra_fx)} 层，示例:")
        for layer in extra_fx[:args.limit]:
            print(f"  {layer['name']} ({layer['type']})")
        exit_code = 1
    if extra_ort:
        print(f"ORT 比 FX 多 {len(extra_ort)} 层，示例:")
        for layer in extra_ort[:args.limit]:
            print(f"  {layer['name']} ({layer['type']})")
        exit_code = 1

    fx_counts = summarize_counts(fx_layers)
    ort_counts = summarize_counts(ort_layers)
    missing_types = [t for t in ort_counts if ort_counts[t] != fx_counts.get(t, 0)]
    if missing_types:
        print("按类型计数差异:")
        for t in missing_types[:args.limit]:
            print(f"  {t}: FX={fx_counts.get(t,0)} ORT={ort_counts[t]}")
        exit_code = 1

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
