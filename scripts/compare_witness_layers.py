#!/usr/bin/env python3
"""对比 ONNX 节点与 witness 层顺序，输出差异列表。"""

import argparse
import json
import sys
from pathlib import Path

import onnx


def load_witness_layers(path: Path):
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    layers = data.get('layers', [])
    return layers


def compare_layers(onnx_nodes, witness_layers):
    min_len = min(len(onnx_nodes), len(witness_layers))
    mismatches = []
    for idx in range(min_len):
        node = onnx_nodes[idx]
        layer = witness_layers[idx]
        node_name = node.get('name') or node.get('type_key') or f"idx_{idx}"
        layer_name = layer.get('name')
        if node.get('type') != layer.get('type'):
            mismatches.append((idx, node_name, node.get('type'), layer_name, layer.get('type')))
    return mismatches


def main():
    parser = argparse.ArgumentParser(description="对比 ONNX 节点与 witness 层")
    parser.add_argument('--onnx', required=True, type=Path, help='ONNX 模型路径')
    parser.add_argument('--witness', required=True, type=Path, help='witness JSON 路径')
    parser.add_argument('--limit', type=int, default=20, help='最多展示的差异条数')
    parser.add_argument('--allow-mismatch', action='store_true', help='仅输出差异但不返回非零')
    args = parser.parse_args()

    onnx_nodes = []
    model = onnx.load(str(args.onnx))
    for idx, node in enumerate(model.graph.node):
        onnx_nodes.append({
            "name": node.name or f"{node.op_type}_{idx}",
            "type": node.op_type,
        })
    witness_layers = load_witness_layers(args.witness)

    print(f"ONNX 节点数: {len(onnx_nodes)}")
    print(f"Witness 层数: {len(witness_layers)}")

    mismatches = compare_layers(onnx_nodes, witness_layers)
    exit_code = 0
    mismatch_found = False
    if mismatches:
        print(f"发现 {len(mismatches)} 处类型不匹配 (仅展示前 {args.limit} 条):")
        for idx, node_name, node_type, layer_name, layer_type in mismatches[:args.limit]:
            print(f"  [idx={idx}] ONNX {node_name}({node_type}) ≠ Witness {layer_name}({layer_type})")
        mismatch_found = True
    else:
        print("类型顺序完全一致。")

    length_mismatch = False
    if len(onnx_nodes) != len(witness_layers):
        if len(onnx_nodes) > len(witness_layers):
            extra = onnx_nodes[len(witness_layers):]
            print(f"ONNX 比 witness 多 {len(extra)} 层，起始节点: {[n.get('name') for n in extra[:args.limit]]}")
        else:
            extra = witness_layers[len(onnx_nodes):]
            print(f"Witness 比 ONNX 多 {len(extra)} 层，起始层: {[n.get('name') for n in extra[:args.limit]]}")
        length_mismatch = True

    if (mismatch_found or length_mismatch) and not args.allow_mismatch:
        exit_code = 1

    sys.exit(exit_code)

if __name__ == '__main__':
    main()
