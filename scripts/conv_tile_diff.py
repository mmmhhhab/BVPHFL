#!/usr/bin/env python3
"""
辅助脚本：对比 witness 中单个 Conv tile 的 im2col × weight 结果与记录的 raw_output。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _find_layer(layers: list[Dict[str, Any]], name: Optional[str], index: Optional[int]) -> Dict[str, Any]:
    if name:
        for layer in layers:
            if layer.get("name") == name:
                return layer
        raise ValueError(f"未找到名为 {name} 的层")
    if index is not None:
        if 0 <= index < len(layers):
            return layers[index]
        raise ValueError(f"层索引 {index} 超出范围 (len={len(layers)})")
    raise ValueError("需要提供 layer name 或 layer index")


def _select_tile(layer: Dict[str, Any], tile_id: Optional[str], tile_index: Optional[int]) -> Dict[str, Any]:
    tiles = layer.get("tile_outputs") or []
    if not tiles:
        raise ValueError(f"layer {layer.get('name')} 缺少 tile_outputs")
    if tile_id:
        for tile in tiles:
            if tile.get("tile_id") == tile_id:
                return tile
        raise ValueError(f"layer {layer.get('name')} 未找到 tile_id={tile_id}")
    if tile_index is not None:
        for tile in tiles:
            idx = tile.get("tile_index")
            if idx == tile_index:
                return tile
        raise ValueError(f"layer {layer.get('name')} 未找到 tile_index={tile_index}")
    return tiles[0]


def _extract_weights(attrs: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    extra = attrs.get("extra_inputs") or []
    weight_entry = None
    bias_entry = None
    for entry in extra:
        shape = entry.get("shape") or []
        if len(shape) == 4:
            weight_entry = entry
        elif len(shape) == 1:
            bias_entry = entry
    if weight_entry is None or bias_entry is None:
        raise ValueError("未在 extra_inputs 中找到 conv weights/bias")
    weight_shape = weight_entry["shape"]
    oc, ic, kh, kw = [int(dim) for dim in weight_shape[:4]]
    weights = np.array(weight_entry["quantized"], dtype=np.int64).reshape(oc, ic * kh * kw)
    bias = np.array(bias_entry["quantized"], dtype=np.int64).reshape(oc, 1)
    return weights, bias


def compare_tile(args: argparse.Namespace) -> None:
    witness = _load_json(Path(args.witness))
    layers = witness.get("layers") or []
    layer = _find_layer(layers, args.layer_name, args.layer_index)
    tile = _select_tile(layer, args.tile_id, args.tile_index)

    weights, bias = _extract_weights(layer.get("attrs") or {})
    quant_scale = float(args.quant_scale or witness.get("quant_scale") or 1024)
    weights_fp = weights.astype(np.float64) / quant_scale
    bias_fp = bias.astype(np.float64) / quant_scale

    im2col_info = tile.get("im2col") or {}
    rows = int(im2col_info.get("rows", 0))
    cols = int(im2col_info.get("cols", 0))
    data = im2col_info.get("data") or []
    if rows * cols != len(data):
        raise ValueError(f"im2col 大小不匹配: rows={rows} cols={cols} len(data)={len(data)}")
    # witness 中的 im2col 数据是“按列”展开的：每个输出位置(col)的所有通道与 kernel 元素
    # 会连续出现在 data 数组中。因此在还原成矩阵时需要以列主序重新排列，否则
    # weights @ im2col 将会和电路/ witness 的顺序不一致。
    im2col_raw = np.array(data, dtype=np.int64).reshape(rows, cols, order="F")
    im2col = im2col_raw.astype(np.float64) / quant_scale

    computed = (weights_fp @ im2col) + bias_fp
    computed = computed.reshape(-1)

    recorded = tile.get("raw_output") or tile.get("output")
    if recorded is None:
        raise ValueError("tile 缺少 raw_output/output 字段")
    recorded = np.array(recorded, dtype=np.float64) / quant_scale

    delta = computed - recorded
    max_abs = float(np.max(np.abs(delta)))
    mean_abs = float(np.mean(np.abs(delta)))
    print(f"layer={layer.get('name')} tile={tile.get('tile_id')} rows={rows} cols={cols}")
    print(f"quant_scale={quant_scale} OC={weights.shape[0]} 位置数={cols}")
    print(f"max|Δ|={max_abs:.6f}, mean|Δ|={mean_abs:.6f}")
    mismatch_idx = np.argmax(np.abs(delta))
    print(f"示例差异 pos={int(mismatch_idx)} computed={computed[mismatch_idx]:.6f} recorded={recorded[mismatch_idx]:.6f}")
    if args.dump:
        limit = min(len(delta), args.dump)
        print("前几项 (computed vs recorded):")
        for i in range(limit):
            print(f"  [{i:03d}] {computed[i]: .6f} vs {recorded[i]: .6f}  Δ={delta[i]: .6f}")

    trace_mul = max(0, args.trace_mul or 0)
    if trace_mul > 0:
        oc_idx = args.trace_oc or 0
        col_idx = args.trace_col or 0
        if not (0 <= oc_idx < weights.shape[0]):
            raise ValueError(f"trace_oc={oc_idx} 超出范围 (0..{weights.shape[0]-1})")
        if not (0 <= col_idx < cols):
            raise ValueError(f"trace_col={col_idx} 超出范围 (0..{cols-1})")
        steps = min(trace_mul, rows)
        print(
            f"[trace] oc={oc_idx} col={col_idx} limit={steps} (rows_per_filter={rows})"
        )
        acc_fp = 0.0
        acc_int = 0
        for idx in range(steps):
            w_int = int(weights[oc_idx, idx])
            inp_int = int(im2col_raw[idx, col_idx])
            w_fp = weights_fp[oc_idx, idx]
            inp_fp = im2col[idx, col_idx]
            prod_fp = w_fp * inp_fp
            acc_fp += prod_fp
            acc_int += w_int * inp_int
            print(
                f"  step={idx:03d} weight_int={w_int:7d} input_int={inp_int:6d} "
                f"weight_fp={w_fp: .6f} input_fp={inp_fp: .6f} prod_fp={prod_fp: .6f} "
                f"acc_fp={acc_fp: .6f} acc_int={acc_int}"
            )
        bias_int = int(bias[oc_idx, 0])
        bias_val = bias_fp[oc_idx, 0]
        print(
            f"  bias_int={bias_int} bias_fp={bias_val: .6f} total_fp (acc+bias)={(acc_fp + bias_val): .6f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="对比 Conv tile 计算结果与 witness 记录")
    parser.add_argument("--witness", required=True, help="Inference witness JSON 路径")
    parser.add_argument("--layer-name", help="目标层名称（例如 /conv1/Conv）")
    parser.add_argument("--layer-index", type=int, help="若未指定名称，可通过索引选择层")
    parser.add_argument("--tile-id", help="tile_id（可从 witness 中查询）")
    parser.add_argument("--tile-index", type=int, help="tile_index（默认 0）")
    parser.add_argument("--quant-scale", type=float, help="量化缩放，默认读取 witness.quant_scale 或 1024")
    parser.add_argument("--dump", type=int, default=0, help="打印前 N 个位置的 computed/recorded 数值")
    parser.add_argument(
        "--trace-mul",
        type=int,
        default=0,
        help="打印前 N 个乘积的权重/输入/累加（结合 --trace-oc / --trace-col 使用）",
    )
    parser.add_argument(
        "--trace-oc",
        type=int,
        default=0,
        help="Trace 时选择的输出通道索引（默认 0）",
    )
    parser.add_argument(
        "--trace-col",
        type=int,
        default=0,
        help="Trace 时选择的输出位置列索引（默认 0）",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    compare_tile(args)


if __name__ == "__main__":
    main()
