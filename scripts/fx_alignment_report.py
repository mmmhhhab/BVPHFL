#!/usr/bin/env python3
"""分析 FX witness 中的 onnx_name / onnx_mismatch 信息，帮助排查未对齐层。"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List

import onnx


def load_layers(witness_path: Path) -> List[dict]:
    data = json.loads(witness_path.read_text())
    return data.get("layers", [])


def summarize_layers(layers: List[dict]):
    mismatched = []
    missing_name = []
    for layer in layers:
        attrs = layer.get("attrs", {})
        if attrs.get("onnx_mismatch"):
            mismatched.append(layer)
        if not attrs.get("onnx_name"):
            missing_name.append(layer)
    return mismatched, missing_name


def load_onnx_names(onnx_path: Path) -> List[str]:
    model = onnx.load(str(onnx_path))
    names = []
    for node in model.graph.node:
        names.append(node.name or f"{node.op_type}_{len(names)}")
    return names


def main():
    parser = argparse.ArgumentParser(description="FX witness 对齐报告")
    parser.add_argument("--witness", required=True, type=Path, help="FX 生成的 witness 文件")
    parser.add_argument("--onnx", type=Path, help="可选的 ONNX 模型路径")
    parser.add_argument("--limit", type=int, default=20, help="最多展示的 mismatch 条数")
    args = parser.parse_args()

    layers = load_layers(args.witness)
    print(f"载入 witness: {args.witness} (layers={len(layers)})")

    mismatched, missing_name = summarize_layers(layers)
    print(f"onnx_mismatch 层数: {len(mismatched)}")
    if mismatched:
        counter = Counter(layer["type"] for layer in mismatched)
        print("  按类型统计: ")
        for layer_type, count in counter.most_common(args.limit):
            print(f"    {layer_type}: {count}")
        print("  示例:")
        for layer in mismatched[:args.limit]:
            attrs = layer.get("attrs", {})
            print(f"    {layer['name']} -> {layer['type']} (onnx={attrs.get('onnx_name')})")

    missing_count = len(missing_name)
    print(f"缺少 onnx_name 的层数: {missing_count}")
    if missing_name:
        for layer in missing_name[:args.limit]:
            print(f"    {layer['name']} ({layer['type']})")

    if args.onnx:
        onnx_names = load_onnx_names(args.onnx)
        matched_names = {layer.get("attrs", {}).get("onnx_name") for layer in layers if layer.get("attrs")}
        missing_nodes = [name for name in onnx_names if name and name not in matched_names]
        print(f"ONNX 节点数: {len(onnx_names)}")
        print(f"FX witness 中记录的 onnx_name 数: {len([n for n in matched_names if n])}")
        if missing_nodes:
            print(f"FX 未匹配的 ONNX 节点: {len(missing_nodes)} (展示前 {args.limit} 个)")
            for name in missing_nodes[:args.limit]:
                print(f"    {name}")
        else:
            print("FX 已为所有 ONNX 节点记录 onnx_name。")


if __name__ == "__main__":
    main()
