#!/usr/bin/env python3
"""
基于 ONNX Runtime 的完整 Witness 生成器
解决 PyTorch Hook 无法捕获所有算子的问题
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, NamedTuple, Sequence
import math
import numpy as np

from stage_spec_utils import (
    emit_stage_spec_for_witness,
    relative_stage_spec_path,
    verify_stage_hash_chain,
)

try:
    import onnx
    import onnxruntime as ort

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
    logging.warning("ONNX/ONNXRuntime not available, witness generation will be limited")

INT_TENSOR_TYPES = set()
BOOL_TENSOR_TYPES = set()
PROXYZK_SKIP_OPS = set()
PROXYZK_ELEMENTWISE_OPS = {"Add", "Sub", "Mul", "Div"}
VIEW_LAYER_TYPES = {"Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "Identity", "View", "Expand"}
if HAS_ONNX:
    INT_TENSOR_TYPES = {
        onnx.TensorProto.INT8,
        onnx.TensorProto.INT16,
        onnx.TensorProto.INT32,
        onnx.TensorProto.INT64,
        onnx.TensorProto.UINT8,
        onnx.TensorProto.UINT16,
        onnx.TensorProto.UINT32,
        onnx.TensorProto.UINT64,
    }
    BOOL_TENSOR_TYPES = {onnx.TensorProto.BOOL}
    PROXYZK_SKIP_OPS = {
        "Conv",
        "ConvInteger",
        "InstanceNormalization",
        "BatchNormalization",
        # Constant/Shape/Flatten witness 现在需要进入 ProxyZK，对齐阶段不可再跳过
    }
DEFAULT_WEIGHT_SCALE = 10_000

# 与 Rust 侧 `model/src/circuits/ml_ops/onnx.rs` 的 convert_node() 对齐的“可证明算子”集合。
# audit 用于回答“该 ONNX 是否在 ProxyZK 的语义覆盖范围内”，默认应当严格。
PROXYZK_SUPPORTED_ONNX_OPS = {
    "Gemm",
    "MatMul",
    "Relu",
    "Softmax",
    "Sigmoid",
    "Tanh",
    "Conv",
    "BatchNormalization",
    "InstanceNormalization",
    "LayerNormalization",
    "Flatten",
    "Reshape",
    "Dropout",
    "MaxPool",
    "AveragePool",
    "GlobalAveragePool",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pad",
    "Clip",
    "ReduceMean",
    "Concat",
    "Split",
    "Chunk",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Constant",
    "Shape",
}

# 允许存在但对语义无影响/可安全跳过的算子（仅用于 audit 输出，不代表 Rust 一定会跳过）。
PROXYZK_AUDIT_PASS_THROUGH_OPS = {
    "Identity",
}


def _onnx_ops_summary(model: "onnx.ModelProto") -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for node in getattr(model.graph, "node", []):
        op = getattr(node, "op_type", "") or ""
        if not op:
            continue
        counts[op] = counts.get(op, 0) + 1
    return {"counts": dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))}  # stable


def _onnx_ops_diff(summary: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    counts = summary.get("counts") or {}
    unknown: List[str] = []
    passthrough: List[str] = []
    for op in counts.keys():
        if op in PROXYZK_SUPPORTED_ONNX_OPS:
            continue
        if op in PROXYZK_AUDIT_PASS_THROUGH_OPS:
            passthrough.append(op)
            continue
        unknown.append(op)
    return unknown, passthrough


def _normalize_op_type(layer: Dict[str, Any]) -> str:
    for key in ("type", "layer_type", "op_type"):
        value = layer.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _ops_summary(layers: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for layer in layers:
        if not isinstance(layer, dict):
            continue
        op = _normalize_op_type(layer)
        if not op:
            continue
        counts[op] = counts.get(op, 0) + 1
    flags = {
        "has_softmax": counts.get("Softmax", 0) > 0,
        "has_activations": any(counts.get(k, 0) > 0 for k in ("Sigmoid", "Tanh", "Gelu")),
        "has_norm": any(counts.get(k, 0) > 0 for k in ("BatchNormalization", "InstanceNormalization", "Norm")),
        "has_clip": counts.get("Clip", 0) > 0,
        "has_elementwise": any(counts.get(k, 0) > 0 for k in ("Add", "Sub", "Mul", "Div")),
        "has_maxpool": counts.get("MaxPool", 0) > 0,
        "has_avgpool": any(counts.get(k, 0) > 0 for k in ("AveragePool", "GlobalAveragePool", "AvgPool")),
        "has_flatten": counts.get("Flatten", 0) > 0,
        "has_padding": any(counts.get(k, 0) > 0 for k in ("Pad", "Padding")),
        "has_concat": counts.get("Concat", 0) > 0,
        "has_split": counts.get("Split", 0) > 0,
        "has_constant": counts.get("Constant", 0) > 0,
    }
    return {"counts": counts, "flags": flags}


def _stage_spec_env_snapshot() -> Dict[str, Any]:
    keys = [
        "PROXYZK_EMIT_STAGE_SPEC",
        "PROXYZK_STAGE_USE_TILES",
        "PROXYZK_STAGE_AUTO_TILE",
        "PROXYZK_STAGE_TILE_ROW_CHUNK",
        "PROXYZK_STAGE_TILE_COL_CHUNK",
        "PROXYZK_STAGE_TILE_LIMIT",
        "PROXYZK_STAGE_FORCE_SYNTH_TILE",
        "PROXYZK_STAGE_TILE_ONLY_OPS",
        "PROXYZK_STAGE_TILE_MIN_OUTPUTS",
        "PROXYZK_STAGE_CHUNK",
        "PROXYZK_STAGE_CHUNK_OUTPUTS",
        "PROXYZK_STAGE_MAX_OUTPUT",
        "PROXYZK_STAGE_MAX_K",
        "INFERENCE_TARGET_K",
        "INFERENCE_TARGET_STAGE_K",
        "INFERENCE_STAGE_MAX_K",
    ]
    snapshot: Dict[str, Any] = {}
    for key in keys:
        if key in os.environ:
            snapshot[key] = os.environ.get(key)
    return snapshot


def _chunk_hint_from_env(name: str) -> int:
    raw = os.getenv(name)
    if not raw:
        return 0
    try:
        value = int(raw.strip())
    except ValueError:
        return 0
    return value if value > 0 else 0


def _weight_scale_from_env() -> int:
    raw = os.getenv("PROXYZK_WEIGHT_SCALE")
    if raw is not None:
        try:
            value = int(raw.strip())
            if value > 0:
                return value
        except ValueError:
            pass
    return DEFAULT_WEIGHT_SCALE


def _mode_from_env() -> str:
    raw = os.getenv("PROXYZK_WITNESS_MODE", "default")
    mode = raw.strip().lower()
    return mode or "default"

def _quant_scale_from_env(default: int = 1024) -> int:
    raw = os.getenv("PROXYZK_QUANT_SCALE")
    if raw is None:
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return value if value > 0 else default

def _parse_optional_bool_env(name: str) -> Optional[bool]:
    raw = os.getenv(name)
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return None


def _parse_debug_layers_env() -> List[str]:
    raw = os.getenv("PROXYZK_WITNESS_DEBUG_LAYERS", "")
    layers: List[str] = []
    for token in raw.split(","):
        trimmed = token.strip()
        if trimmed:
            layers.append(trimmed)
    return layers


def _parse_debug_limit_env(default: int = 8) -> int:
    raw = os.getenv("PROXYZK_WITNESS_DEBUG_LIMIT")
    if not raw:
        return default
    try:
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default


WITNESS_DEBUG_LAYERS = _parse_debug_layers_env()
WITNESS_DEBUG_LIMIT = _parse_debug_limit_env()
def _resolve_chunk_hint(primary: str, *fallbacks: str) -> int:
    value = _chunk_hint_from_env(primary)
    if value > 0:
        return value
    for name in fallbacks:
        alt = _chunk_hint_from_env(name)
        if alt > 0:
            return alt
    return 0


CONV_CHUNK_HINT = _resolve_chunk_hint("PROXYZK_CONV_CHUNK_HINT", "PROXYZK_CONV_CHUNK")
LINEAR_CHUNK_HINT = _resolve_chunk_hint("PROXYZK_LINEAR_CHUNK_HINT")


def _auto_chunk_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on", "auto"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    return default


AUTO_CONV_CHUNK_ENABLED = _auto_chunk_flag("PROXYZK_AUTO_CONV_CHUNK", False)
AUTO_LINEAR_CHUNK_ENABLED = _auto_chunk_flag("PROXYZK_AUTO_LINEAR_CHUNK", True)
AUTO_CONV_CHUNK_TARGET = _chunk_hint_from_env("PROXYZK_AUTO_CONV_CHUNK_TARGET") or 512
AUTO_LINEAR_CHUNK_TARGET = _chunk_hint_from_env("PROXYZK_AUTO_LINEAR_CHUNK_TARGET") or 8192

_enable_chunk_layers = _parse_optional_bool_env("PROXYZK_ENABLE_CHUNK_LAYERS")
if _enable_chunk_layers is None:
    ENABLE_CHUNK_LAYER_SPLIT = (
        CONV_CHUNK_HINT > 0
        or LINEAR_CHUNK_HINT > 0
        or AUTO_CONV_CHUNK_ENABLED
        or AUTO_LINEAR_CHUNK_ENABLED
    )
else:
    ENABLE_CHUNK_LAYER_SPLIT = _enable_chunk_layers


def _stage_tile_chunk_from_env(names: Sequence[str]) -> int:
    for name in names:
        raw = os.getenv(name)
        if not raw:
            continue
        try:
            value = int(raw.strip())
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return 0


STAGE_TILE_ROW_CHUNK = _stage_tile_chunk_from_env(
    ["PROXYZK_STAGE_TILE_ROW_CHUNK", "INFERENCE_STAGE_TILE_ROW_CHUNK"]
)
STAGE_TILE_COL_CHUNK = _stage_tile_chunk_from_env(
    ["PROXYZK_STAGE_TILE_COL_CHUNK", "INFERENCE_STAGE_TILE_COL_CHUNK"]
)

GENERIC_TILE_LAYER_TYPES = {
    "Relu",
    "LeakyRelu",
    "Clip",
    "Sigmoid",
    "Tanh",
    "BatchNormalization",
    "InstanceNormalization",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "MaxPool",
    "AveragePool",
}


def _compute_chunk_plan(total_outputs: int, chunk_size: int, output_shape: List[int]) -> Optional[Dict[str, Any]]:
    if chunk_size <= 0 or total_outputs <= chunk_size:
        return None
    chunk_count = math.ceil(total_outputs / chunk_size)
    last_chunk = total_outputs - chunk_size * (chunk_count - 1)
    return {
        "mode": "contiguous",
        "chunk_size": chunk_size,
        "chunk_count": chunk_count,
        "total_outputs": total_outputs,
        "last_chunk_size": last_chunk,
        "output_shape": output_shape,
    }


def _maybe_attach_chunk_plan(layer: Dict[str, Any], op_type: str) -> None:
    outputs = layer.get("output") or []
    total_outputs = len(outputs)
    if total_outputs == 0:
        return
    chunk_hint = 0
    auto_target = 0
    if op_type == "Conv":
        chunk_hint = CONV_CHUNK_HINT
        if chunk_hint <= 0 and AUTO_CONV_CHUNK_ENABLED:
            auto_target = AUTO_CONV_CHUNK_TARGET
    elif op_type in {"Gemm", "MatMul"}:
        chunk_hint = LINEAR_CHUNK_HINT
        if chunk_hint <= 0 and AUTO_LINEAR_CHUNK_ENABLED:
            auto_target = AUTO_LINEAR_CHUNK_TARGET
    if chunk_hint <= 0 and auto_target > 0:
        chunk_hint = min(total_outputs, max(1, auto_target))
    if chunk_hint <= 0:
        return
    output_shape = layer.get("output_shape") or []
    plan = _compute_chunk_plan(total_outputs, chunk_hint, output_shape)
    if not plan:
        return
    attrs = dict(layer.get("attrs") or {})
    attrs["chunk_plan"] = plan
    layer["attrs"] = attrs


def _maybe_expand_layer_chunks(layer: Dict[str, Any], logger=None) -> List[Dict[str, Any]]:
    if not ENABLE_CHUNK_LAYER_SPLIT:
        return [layer]
    attrs = layer.get("attrs") or {}
    plan = attrs.get("chunk_plan")
    if not plan:
        return [layer]

    mode = plan.get("mode", "contiguous")
    if mode != "contiguous":
        if logger is not None:
            logger.warning(
                "暂不支持 chunk 模式 %s (layer=%s)，退回未切块输出",
                mode,
                layer.get("name"),
            )
        return [layer]

    outputs = layer.get("output") or []
    total_outputs = len(outputs)
    if total_outputs == 0:
        return [layer]

    chunk_size = int(plan.get("chunk_size") or 0)
    chunk_count = int(plan.get("chunk_count") or 0)
    if chunk_size <= 0 or chunk_count <= 0:
        return [layer]

    expected_total = int(plan.get("total_outputs") or total_outputs)
    if expected_total <= 0:
        expected_total = total_outputs

    parent_shape = list(layer.get("output_shape") or [])
    raw_output_full = layer.get("raw_output")
    output_fp_full = layer.get("output_fp")

    chunk_layers: List[Dict[str, Any]] = []
    for chunk_idx in range(chunk_count):
        offset = chunk_idx * chunk_size
        remaining = expected_total - offset
        if remaining <= 0:
            break
        chunk_len = chunk_size if remaining > chunk_size else remaining
        end = min(offset + chunk_len, total_outputs)
        chunk_len = end - offset
        if chunk_len <= 0:
            break

        chunk_layer = dict(layer)
        chunk_layer["name"] = f"{layer['name']}_chunk{chunk_idx:03d}"
        chunk_layer["output_shape"] = [chunk_len]
        chunk_layer["output"] = outputs[offset:end]

        if isinstance(raw_output_full, list):
            chunk_layer["raw_output"] = raw_output_full[offset:end]
        elif "raw_output" in chunk_layer:
            chunk_layer.pop("raw_output", None)

        selected_indices_full = layer.get("selected_indices")
        if isinstance(selected_indices_full, list):
            chunk_layer["selected_indices"] = selected_indices_full[offset:end]
        elif "selected_indices" in chunk_layer:
            chunk_layer.pop("selected_indices", None)

        if isinstance(output_fp_full, list):
            chunk_layer["output_fp"] = output_fp_full[offset:end]
        elif "output_fp" in chunk_layer:
            chunk_layer.pop("output_fp", None)

        chunk_attrs = dict(attrs)
        chunk_attrs["chunk_virtual_layer"] = True
        chunk_attrs["chunk_info"] = {
            "parent": layer.get("name"),
            "index": chunk_idx,
            "count": chunk_count,
            "offset": offset,
            "length": chunk_len,
            "total_outputs": expected_total,
            "nominal_chunk_size": chunk_size,
            "is_last": chunk_idx == chunk_count - 1 or end >= total_outputs,
        }
        if parent_shape:
            chunk_attrs["chunk_info"]["parent_output_shape"] = parent_shape
        chunk_layer["attrs"] = chunk_attrs

        chunk_layers.append(chunk_layer)

    if not chunk_layers:
        if logger is not None:
            logger.warning(
                "chunk_plan 生效失败 (layer=%s, chunk_size=%s, chunk_count=%s)",
                layer.get("name"),
                chunk_size,
                chunk_count,
            )
        return [layer]

    return chunk_layers


class ConvTileConfig(NamedTuple):
    enabled: bool
    tile_h: int
    tile_w: int
    stride_h: int
    stride_w: int
    layer_filter: Tuple[str, ...]
    record_raw: bool
    record_selected: bool


def _parse_tile_layer_filter() -> Tuple[str, ...]:
    raw = os.getenv("PROXYZK_TILE_LAYERS") or os.getenv("INFERENCE_TILE_LAYERS")
    if not raw:
        return tuple()
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    return tuple(tokens)


def _resolve_conv_tile_config() -> ConvTileConfig:
    tile_size = _resolve_chunk_hint(
        "PROXYZK_CONV_TILE",
        "PROXYZK_TILE_SIZE",
        "INFERENCE_TILE_SIZE",
    )
    tile_h = _resolve_chunk_hint(
        "PROXYZK_CONV_TILE_H",
        "PROXYZK_TILE_H",
        "INFERENCE_TILE_H",
    )
    tile_w = _resolve_chunk_hint(
        "PROXYZK_CONV_TILE_W",
        "PROXYZK_TILE_W",
        "INFERENCE_TILE_W",
    )
    if tile_h <= 0:
        tile_h = tile_size
    if tile_w <= 0:
        tile_w = tile_size
    stride_common = _resolve_chunk_hint(
        "PROXYZK_CONV_TILE_STRIDE",
        "PROXYZK_TILE_STRIDE",
        "INFERENCE_TILE_STRIDE",
    )
    stride_h = _resolve_chunk_hint(
        "PROXYZK_CONV_TILE_STRIDE_H",
        "PROXYZK_TILE_STRIDE_H",
        "INFERENCE_TILE_STRIDE_H",
    )
    stride_w = _resolve_chunk_hint(
        "PROXYZK_CONV_TILE_STRIDE_W",
        "PROXYZK_TILE_STRIDE_W",
        "INFERENCE_TILE_STRIDE_W",
    )
    if stride_h <= 0:
        stride_h = stride_common or tile_h
    if stride_w <= 0:
        stride_w = stride_common or tile_w
    tile_h, tile_w, stride_h, stride_w = _apply_tile_preset_defaults(
        tile_h, tile_w, stride_h, stride_w
    )
    if tile_h > 0 and stride_h > tile_h:
        stride_h = tile_h
    if tile_w > 0 and stride_w > tile_w:
        stride_w = tile_w
    layer_filter = _parse_tile_layer_filter()
    record_raw_env = _parse_optional_bool_env("PROXYZK_TILE_RECORD_RAW")
    record_selected_env = _parse_optional_bool_env("PROXYZK_TILE_RECORD_SELECTED")
    record_raw = True if record_raw_env is None else record_raw_env
    record_selected = True if record_selected_env is None else record_selected_env
    enabled = tile_h > 0 and tile_w > 0 and stride_h > 0 and stride_w > 0
    if not enabled:
        return ConvTileConfig(False, 0, 0, 0, 0, layer_filter, record_raw, record_selected)
    return ConvTileConfig(True, tile_h, tile_w, stride_h, stride_w, layer_filter, record_raw, record_selected)


def _apply_tile_preset_defaults(
    tile_h: int, tile_w: int, stride_h: int, stride_w: int
) -> Tuple[int, int, int, int]:
    preset = os.getenv("PROXYZK_TILE_PRESET") or os.getenv("INFERENCE_TILE_PRESET")
    if not preset:
        return tile_h, tile_w, stride_h, stride_w
    token = preset.strip().lower()
    if not token:
        return tile_h, tile_w, stride_h, stride_w
    presets = {"small": 8, "tiny": 6, "micro": 4}
    target = presets.get(token)
    if target is None:
        return tile_h, tile_w, stride_h, stride_w
    if tile_h <= 0:
        tile_h = target
    if tile_w <= 0:
        tile_w = target
    if stride_h <= 0:
        stride_h = target
    if stride_w <= 0:
        stride_w = target
    return tile_h, tile_w, stride_h, stride_w


def _maybe_build_im2col_payload(
    layer: Dict[str, Any],
    input_arr: Optional[np.ndarray],
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
) -> Optional[Dict[str, Any]]:
    if input_arr is None:
        return None
    if input_arr.size == 0:
        return None
    if (layer.get("type") or "").lower() not in {"conv", "convinteger"}:
        return None
    attrs = layer.get("attrs") or {}
    kernel = attrs.get("kernel_shape") or [1, 1]
    if len(kernel) < 2:
        return None
    kernel_h, kernel_w = int(kernel[0]), int(kernel[1])
    dilations = attrs.get("dilations") or [1, 1]
    if len(dilations) < 2:
        dilations = [1, 1]
    dilation_h, dilation_w = int(dilations[0]), int(dilations[1])
    strides = attrs.get("strides") or [1, 1]
    if len(strides) < 2:
        strides = [1, 1]
    stride_h, stride_w = int(strides[0]), int(strides[1])
    pads = attrs.get("pads") or [0, 0, 0, 0]
    pad_top, pad_bottom, pad_left, pad_right = _normalize_conv_pads(pads)
    if stride_h <= 0 or stride_w <= 0:
        return None
    batch, channels, in_h, in_w = input_arr.shape
    if batch != 1 or channels <= 0:
        return None
    rows_per_channel = kernel_h * kernel_w
    rows_total = channels * rows_per_channel
    tile_height = max(row_end - row_start, 0)
    tile_width = max(col_end - col_start, 0)
    if tile_height <= 0 or tile_width <= 0:
        return None
    columns_total = tile_height * tile_width
    if columns_total == 0:
        return None
    data: List[int] = []
    for oh_global in range(row_start, row_end):
        for ow_global in range(col_start, col_end):
            for c in range(channels):
                for kh in range(kernel_h):
                    ih = oh_global * stride_h + kh * dilation_h - pad_top
                    for kw in range(kernel_w):
                        iw = ow_global * stride_w + kw * dilation_w - pad_left
                        if 0 <= ih < in_h and 0 <= iw < in_w:
                            value = int(input_arr[0, c, ih, iw])
                        else:
                            value = 0
                        data.append(value)
    if len(data) != rows_total * columns_total:
        return None
    return {
        "rows": rows_total,
        "cols": columns_total,
        "data": data,
    }


def _normalize_conv_pads(values: Sequence[int]) -> Tuple[int, int, int, int]:
    pads = list(values) + [0, 0, 0, 0]
    pad_top = int(pads[0])
    pad_left = int(pads[1])
    pad_bottom = int(pads[2])
    pad_right = int(pads[3])
    return pad_top, pad_bottom, pad_left, pad_right


def _compute_tile_ranges(total: int, window: int, stride: int) -> List[Tuple[int, int]]:
    if total <= 0:
        return []
    if window <= 0 or window >= total:
        return [(0, total)]
    if stride <= 0:
        stride = window
    ranges: List[Tuple[int, int]] = []
    start = 0
    last_start = -1
    limit = max(total - window, 0)
    while start <= limit:
        if start == last_start:
            break
        end = min(start + window, total)
        ranges.append((start, end))
        if end >= total:
            break
        last_start = start
        start += stride
        if start > limit and end < total:
            start = limit
    if ranges:
        last_start, last_end = ranges[-1]
        if last_end < total:
            ranges.append((total - window, total))
    else:
        ranges.append((0, total))
    # 去重并排序，避免由于 stride 调整导致的重复
    dedup: List[Tuple[int, int]] = []
    for pair in ranges:
        if not dedup or dedup[-1] != pair:
            dedup.append(pair)
    return dedup


def _reshape_layer_tensor(data: Optional[List[int]], shape: List[int], *, dtype=np.int64, logger=None, layer_name: str = "") -> Optional[np.ndarray]:
    if not data:
        return None
    if not shape:
        return None
    try:
        arr = np.asarray(data, dtype=dtype)
        arr = arr.reshape(tuple(int(dim) for dim in shape))
        return arr
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.debug("[tile] layer %s reshape 失败: %s", layer_name, exc)
        return None


def _layer_matches_filter(layer_name: str, filters: Tuple[str, ...]) -> bool:
    if not filters:
        return True
    lowered = layer_name.lower()
    return any(token.lower() in lowered for token in filters)


def _select_extra_input_entry(layer: Dict[str, Any], target_index: int) -> Optional[Dict[str, Any]]:
    attrs = layer.get("attrs") or {}
    extra_inputs = attrs.get("extra_inputs") or []
    for entry in extra_inputs:
        try:
            index = int(entry.get("index"))
        except (TypeError, ValueError):
            continue
        if index == target_index:
            return entry
    return None


def _reshape_extra_input_quant(entry: Optional[Dict[str, Any]], layer_name: str, logger=None) -> Optional[np.ndarray]:
    if not entry:
        return None
    quantized = entry.get("quantized")
    shape = entry.get("shape") or []
    if not quantized or not shape:
        return None
    return _reshape_layer_tensor(
        quantized,
        [int(dim) for dim in shape],
        dtype=np.int64,
        layer_name=layer_name,
        logger=logger,
    )


def _build_tile_payload(layer: Dict[str, Any], config: ConvTileConfig, logger=None) -> Optional[Dict[str, Any]]:
    output_shape = list(layer.get("output_shape") or [])
    if len(output_shape) < 4:
        return None
    try:
        batch, channels, height, width = [int(dim) for dim in output_shape[:4]]
    except (TypeError, ValueError):
        return None
    if height <= 0 or width <= 0 or batch <= 0 or channels <= 0:
        return None
    input_shape = list(layer.get("input_shape") or [])
    tile_rows = _compute_tile_ranges(height, min(config.tile_h, height), config.stride_h)
    tile_cols = _compute_tile_ranges(width, min(config.tile_w, width), config.stride_w)
    if not tile_rows or not tile_cols:
        return None
    output_arr = _reshape_layer_tensor(layer.get("output"), [batch, channels, height, width], layer_name=layer.get("name", ""), logger=logger)
    if output_arr is None:
        return None
    raw_output_arr = None
    if config.record_raw and layer.get("raw_output"):
        raw_output_arr = _reshape_layer_tensor(layer.get("raw_output"), [batch, channels, height, width], dtype=np.float64, layer_name=layer.get("name", ""), logger=logger)
    input_arr = None
    if layer.get("input"):
        input_arr = _reshape_layer_tensor(
            layer.get("input"),
            layer.get("input_shape") or [],
            dtype=np.int64,
            layer_name=layer.get("name", ""),
            logger=logger,
        )
    selected_arr = None
    if config.record_selected and layer.get("selected_indices"):
        selected_arr = _reshape_layer_tensor(layer.get("selected_indices"), [batch, channels, height, width], dtype=np.int64, layer_name=layer.get("name", ""), logger=logger)

    quant_scale_attr = _coerce_int_value((layer.get("attrs") or {}).get("quant_scale"))
    weight_scale_attr = _coerce_int_value((layer.get("attrs") or {}).get("weight_scale"))
    if weight_scale_attr is None or weight_scale_attr <= 0:
        weight_scale_attr = _weight_scale_from_env()
    weight_arr: Optional[np.ndarray] = None
    if EMIT_CONV_DOT:
        weight_entry = _select_extra_input_entry(layer, 1)
        weight_arr = _reshape_extra_input_quant(weight_entry, layer.get("name", ""), logger=logger)

    tile_entries: List[Dict[str, Any]] = []
    tile_index = 0
    for row_idx, (row_start, row_end) in enumerate(tile_rows):
        for col_idx, (col_start, col_end) in enumerate(tile_cols):
            tile_slice = output_arr[:, :, row_start:row_end, col_start:col_end]
            if tile_slice.size == 0:
                continue
            entry: Dict[str, Any] = {
                "tile_index": tile_index,
                "tile_id": f"{layer.get('name', 'layer')}_tile_r{row_start:03d}_c{col_start:03d}",
                "grid_row": row_idx,
                "grid_col": col_idx,
                "row_range": [row_start, row_end],
                "col_range": [col_start, col_end],
                "tile_shape": [batch, channels, row_end - row_start, col_end - col_start],
                "output": tile_slice.reshape(-1).astype(np.int64).tolist(),
            }
            im2col_payload = _maybe_build_im2col_payload(
                layer,
                input_arr,
                row_start,
                row_end,
                col_start,
                col_end,
            )
            if im2col_payload:
                entry["im2col"] = im2col_payload
            if raw_output_arr is not None:
                raw_slice = raw_output_arr[:, :, row_start:row_end, col_start:col_end]
                entry["raw_output"] = raw_slice.reshape(-1).astype(float).tolist()
            if selected_arr is not None:
                selected_slice = selected_arr[:, :, row_start:row_end, col_start:col_end]
                entry["selected_indices"] = selected_slice.reshape(-1).astype(int).tolist()
            if input_arr is not None:
                input_slice = _slice_conv_input_for_tile(
                    layer,
                    input_arr,
                    [row_start, row_end],
                    [col_start, col_end],
                    logger=logger,
                )
                if input_slice is not None:
                    row_slice, col_slice, slice_arr = input_slice
                    row_offset = row_slice[0]
                    col_offset = col_slice[0]
                    tile_input_h = row_slice[1] - row_slice[0]
                    tile_input_w = col_slice[1] - col_slice[0]
                    entry["input_row_offset"] = row_offset
                    entry["input_col_offset"] = col_offset
                    if len(input_shape) >= 4:
                        entry["tile_input_shape"] = [
                            int(input_shape[0]),
                            int(input_shape[1]),
                            tile_input_h,
                            tile_input_w,
                        ]
                    else:
                        entry["tile_input_shape"] = [
                            batch,
                            channels,
                            tile_input_h,
                            tile_input_w,
                        ]
                    if config.record_raw:
                        entry["raw_input"] = (
                            slice_arr.reshape(-1).astype(int).tolist()
                        )
            entry["slice"] = {
                "batch": [0, batch],
                "channel": [0, channels],
                "row": [row_start, row_end],
                "col": [col_start, col_end],
            }
            if (
                EMIT_CONV_DOT
                and weight_arr is not None
                and input_arr is not None
                and quant_scale_attr is not None
                and weight_scale_attr is not None
            ):
                dot_payload = _compute_conv_tile_dots(
                    layer,
                    input_arr,
                    weight_arr,
                    (row_start, row_end),
                    (col_start, col_end),
                    quant_scale=quant_scale_attr,
                    weight_scale=weight_scale_attr,
                    logger=logger,
                )
                if dot_payload is not None:
                    dot_fp_vals, dot_quant_vals = dot_payload
                    if dot_quant_vals:
                        entry["dot_quantized"] = dot_quant_vals
                    if dot_fp_vals is not None:
                        entry["dot_fp"] = dot_fp_vals
            tile_entries.append(entry)
            tile_index += 1

    if not tile_entries:
        return None

    plan = {
        "version": 1,
        "tile_height": config.tile_h,
        "tile_width": config.tile_w,
        "stride_h": config.stride_h,
        "stride_w": config.stride_w,
        "row_tiles": len(tile_rows),
        "col_tiles": len(tile_cols),
        "total_tiles": len(tile_entries),
        "row_ranges": [[start, end] for (start, end) in tile_rows],
        "col_ranges": [[start, end] for (start, end) in tile_cols],
        "output_spatial_shape": [height, width],
        "axis_order": "row-major",
        "overlap_rows": config.stride_h < config.tile_h,
        "overlap_cols": config.stride_w < config.tile_w,
    }
    return {"plan": plan, "tiles": tile_entries}


def _derive_conv_input_span(output_span: List[int], output_limit: int, input_limit: int, stride: int, kernel: int, pad: int) -> Optional[List[int]]:
    if not output_span or output_limit <= 0 or input_limit <= 0:
        return None
    start_out = max(0, min(output_span[0], output_limit))
    end_out = max(0, min(output_span[1], output_limit))
    if end_out <= start_out:
        return None
    raw_start = start_out * max(stride, 1)
    last_out = end_out - 1
    raw_end = last_out * max(stride, 1) + max(kernel, 1)
    start = max(0, raw_start - max(pad, 0))
    end = min(input_limit, raw_end - max(pad, 0))
    if end <= start:
        return None
    return [start, end]


def _slice_conv_input_for_tile(layer: Dict[str, Any], input_arr: Optional[np.ndarray], row_range, col_range, logger=None) -> Optional[Tuple[List[int], List[int], np.ndarray]]:
    if input_arr is None:
        return None
    input_shape = list(layer.get("input_shape") or [])
    if len(input_shape) < 4:
        return None
    attrs = layer.get("attrs") or {}
    kernel = attrs.get("kernel_shape") or []
    stride = attrs.get("strides") or []
    pads = attrs.get("pads") or []
    kernel_h = int(kernel[0]) if kernel else 1
    kernel_w = int(kernel[1]) if len(kernel) >= 2 else kernel_h
    stride_h = int(stride[0]) if stride else 1
    stride_w = int(stride[1]) if len(stride) >= 2 else stride_h
    pad_top = int(pads[0]) if pads else 0
    pad_left = int(pads[1]) if len(pads) >= 2 else pad_top
    output_shape = list(layer.get("output_shape") or [])
    out_h = output_shape[2] if len(output_shape) >= 3 else input_shape[2]
    out_w = output_shape[3] if len(output_shape) >= 4 else input_shape[3]
    row_slice = _derive_conv_input_span(row_range, out_h, input_shape[2], stride_h, kernel_h, pad_top)
    col_slice = _derive_conv_input_span(col_range, out_w, input_shape[3], stride_w, kernel_w, pad_left)
    if not row_slice or not col_slice:
        if logger is not None:
            logger.debug(
                "[tile] 无法推导输入切片 layer=%s row_range=%s col_range=%s", layer.get("name"), row_range, col_range
            )
        return None
    slice_arr = input_arr[:, :, row_slice[0]:row_slice[1], col_slice[0]:col_slice[1]]
    if slice_arr.size == 0:
        return None
    return row_slice, col_slice, slice_arr.copy()


def _compute_conv_tile_dots(
    layer: Dict[str, Any],
    input_arr: Optional[np.ndarray],
    weight_arr: Optional[np.ndarray],
    row_range: Tuple[int, int],
    col_range: Tuple[int, int],
    *,
    quant_scale: Optional[int],
    weight_scale: Optional[int],
    logger=None,
) -> Optional[Tuple[Optional[List[float]], List[int]]]:
    if input_arr is None or weight_arr is None:
        return None
    if quant_scale is None or weight_scale is None:
        return None
    if quant_scale <= 0 or weight_scale <= 0:
        return None
    output_shape = list(layer.get("output_shape") or [])
    if len(output_shape) < 4:
        return None
    attrs = layer.get("attrs") or {}
    pad_top, pad_left, pad_bottom, pad_right = _parse_onnx_pads(attrs.get("pads"), 2)
    stride_h, stride_w = _normalize_onnx_tuple(attrs.get("strides"), 2, 1)
    dilation_h, dilation_w = _normalize_onnx_tuple(attrs.get("dilations"), 2, 1)
    groups = int(attrs.get("group", attrs.get("groups", 1)) or 1)
    batch = input_arr.shape[0]
    if batch != 1:
        if logger is not None:
            logger.debug("[tile-dot] 暂不支持 batch>1 (layer=%s)", layer.get("name"))
        return None
    in_channels_total = input_arr.shape[1]
    if in_channels_total % groups != 0:
        return None
    channels_per_group_input = in_channels_total // groups
    out_channels = weight_arr.shape[0]
    channels_per_group_weight = weight_arr.shape[1] if weight_arr.ndim > 1 else 0
    kernel_h = weight_arr.shape[2] if weight_arr.ndim > 2 else 1
    kernel_w = weight_arr.shape[3] if weight_arr.ndim > 3 else 1
    if channels_per_group_weight != channels_per_group_input:
        return None
    tile_row_start, tile_row_end = row_range
    tile_col_start, tile_col_end = col_range
    if tile_row_end <= tile_row_start or tile_col_end <= tile_col_start:
        return None
    out_channels_per_group = out_channels // groups if groups > 0 else out_channels
    in_h = input_arr.shape[2]
    in_w = input_arr.shape[3]
    dot_ints: List[int] = []
    # dot_ints 是 sum(raw_input * weight_int)，当输入/权重都以
    # quant_scale 量化时，需要除以 quant_scale^2 才能还原到浮点域。
    # 这里不再依赖 weight_scale（其值可能仅用于整数路径或历史兼容），
    # 直接使用 quant_scale^2 计算 dot_fp，确保与电路中 out-bias 完全对齐。
    scale_product = float(quant_scale) * float(quant_scale)
    dot_fp: Optional[List[float]] = [] if scale_product != 0 else None
    for oc in range(out_channels):
        group_idx = oc // out_channels_per_group if out_channels_per_group else 0
        channel_offset = group_idx * channels_per_group_input
        kernel = weight_arr[oc]
        for oh in range(tile_row_start, tile_row_end):
            base_h = oh * stride_h - pad_top
            for ow in range(tile_col_start, tile_col_end):
                base_w = ow * stride_w - pad_left
                acc = 0
                for ic in range(channels_per_group_input):
                    in_channel = channel_offset + ic
                    if in_channel >= in_channels_total:
                        continue
                    for kh in range(kernel_h):
                        ih = base_h + kh * dilation_h
                        if ih < 0 or ih >= in_h:
                            continue
                        for kw in range(kernel_w):
                            iw = base_w + kw * dilation_w
                            if iw < 0 or iw >= in_w:
                                continue
                            inp_val = int(input_arr[0, in_channel, ih, iw])
                            weight_val = int(kernel[ic, kh, kw])
                            acc += inp_val * weight_val
                dot_ints.append(acc)
                if dot_fp is not None and scale_product != 0:
                    dot_fp.append(acc / scale_product)
    if not dot_ints:
        return None
    return (dot_fp if dot_fp else None, dot_ints)


CONV_TILE_CONFIG = _resolve_conv_tile_config()
_emit_conv_dot_flag = _parse_optional_bool_env("PROXYZK_WITNESS_EMIT_DOT")
EMIT_CONV_DOT = True if _emit_conv_dot_flag is None else _emit_conv_dot_flag


def _maybe_attach_conv_tiles(layer: Dict[str, Any], logger=None) -> bool:
    if not CONV_TILE_CONFIG.enabled:
        return False
    layer_type = str(layer.get("type") or "")
    base_type = layer_type.rsplit("/", 1)[-1]
    if base_type.lower() != "conv":
        return False
    layer_name = str(layer.get("name") or "")
    if not _layer_matches_filter(layer_name, CONV_TILE_CONFIG.layer_filter):
        return False
    payload = _build_tile_payload(layer, CONV_TILE_CONFIG, logger=logger)
    if not payload:
        return False
    attrs = dict(layer.get("attrs") or {})
    attrs["tile_plan"] = payload["plan"]
    layer["attrs"] = attrs
    layer["tile_outputs"] = payload["tiles"]
    return True


def _partition_spatial_dimension(length: int, chunk: int) -> List[List[int]]:
    length = int(length or 0)
    if length <= 0:
        return [[0, 0]]
    if chunk <= 0 or chunk >= length:
        return [[0, length]]
    slices: List[List[int]] = []
    cursor = 0
    while cursor < length:
        nxt = min(length, cursor + chunk)
        slices.append([cursor, nxt])
        cursor = nxt
    return slices or [[0, length]]


def _maybe_attach_generic_spatial_tiles(layer: Dict[str, Any], op_type: str) -> bool:
    if STAGE_TILE_ROW_CHUNK <= 0 and STAGE_TILE_COL_CHUNK <= 0:
        return False
    layer_type = str(layer.get("type") or op_type or "")
    base_type = layer_type.rsplit("/", 1)[-1]
    if base_type not in GENERIC_TILE_LAYER_TYPES:
        return False
    output_shape = layer.get("output_shape") or []
    if len(output_shape) < 4:
        return False
    outputs = layer.get("output")
    if not isinstance(outputs, list) or not outputs:
        return False
    rows = _partition_spatial_dimension(output_shape[2], STAGE_TILE_ROW_CHUNK)
    cols = _partition_spatial_dimension(output_shape[3], STAGE_TILE_COL_CHUNK)
    if len(rows) == 1 and len(cols) == 1:
        return False
    try:
        output_arr = np.asarray(outputs, dtype=np.float64)
        output_arr = np.rint(output_arr).astype(np.int64).reshape(output_shape)
    except ValueError:
        return False
    raw_output = layer.get("raw_output") or []
    raw_arr = None
    if isinstance(raw_output, list) and raw_output:
        try:
            raw_arr = np.asarray(raw_output, dtype=np.int64).reshape(output_shape)
        except ValueError:
            raw_arr = None
    tiles: List[Dict[str, Any]] = []
    tile_index = 0
    for row_idx, row_range in enumerate(rows):
        row_start, row_end = row_range
        if row_end <= row_start:
            continue
        for col_idx, col_range in enumerate(cols):
            col_start, col_end = col_range
            if col_end <= col_start:
                continue
            tile_slice = output_arr[:, :, row_start:row_end, col_start:col_end]
            tile_quant = tile_slice.reshape(-1).tolist()
            tile_raw: List[int] = []
            if raw_arr is not None:
                tile_raw = raw_arr[:, :, row_start:row_end, col_start:col_end].reshape(-1).tolist()
            tile_entry = {
                "tile_index": tile_index,
                "tile_id": f"{layer.get('name')}_tile_r{row_idx:03d}_c{col_idx:03d}",
                "grid_row": row_idx,
                "grid_col": col_idx,
                "row_range": [row_start, row_end],
                "col_range": [col_start, col_end],
                "tile_shape": [
                    output_shape[0],
                    output_shape[1],
                    row_end - row_start,
                    col_end - col_start,
                ],
                "output": tile_quant,
                "raw_output": tile_raw,
            }
            tiles.append(tile_entry)
            tile_index += 1
    if not tiles:
        return False
    attrs = dict(layer.get("attrs") or {})
    attrs["tile_plan"] = {
        "tile_height": STAGE_TILE_ROW_CHUNK if STAGE_TILE_ROW_CHUNK > 0 else output_shape[2],
        "tile_width": STAGE_TILE_COL_CHUNK if STAGE_TILE_COL_CHUNK > 0 else output_shape[3],
        "row_tiles": len(rows),
        "col_tiles": len(cols),
        "row_ranges": rows,
        "col_ranges": cols,
        "total_tiles": len(tiles),
    }
    layer["attrs"] = attrs
    layer["tile_outputs"] = tiles
    return True


def _round_div_nearest_int(numerator: int, denom: int) -> Tuple[int, int]:
    if denom <= 0:
        raise ValueError("denom must be positive")
    half = denom // 2
    adjusted = numerator + half if numerator >= 0 else numerator - half
    if adjusted >= 0:
        quotient = adjusted // denom
    else:
        quotient = -((-adjusted) // denom)
    remainder = numerator - quotient * denom
    return quotient, remainder


def _round_away_from_zero(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.where(arr >= 0, np.floor(arr + 0.5), np.ceil(arr - 0.5))


def _coerce_int_value(value: Any) -> Optional[int]:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return None
        return int(round(value))
    return None


def _resolve_pool_tuple(attrs: Dict[str, Any], key: str, fallback: Tuple[int, int]) -> Tuple[int, int]:
    raw = attrs.get(key)
    if isinstance(raw, (list, tuple)) and raw:
        values = [_coerce_int_value(v) for v in raw]
        filtered = [v for v in values if v is not None]
        if len(filtered) == 1:
            return (filtered[0], filtered[0])
        if len(filtered) >= 2:
            return (filtered[0], filtered[1])
    elif isinstance(raw, (int, float)):
        coerced = _coerce_int_value(raw)
        if coerced is not None:
            return (coerced, coerced)
    return fallback


def _resolve_pool_padding(
    attrs: Dict[str, Any],
    input_hw: Tuple[int, int],
    output_hw: Tuple[int, int],
    kernel: Tuple[int, int],
    stride: Tuple[int, int],
    dilations: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    pads = attrs.get("pads")
    pad_values: List[int] = []
    if isinstance(pads, (list, tuple)) and pads:
        for entry in pads:
            coerced = _coerce_int_value(entry)
            pad_values.append(coerced if coerced is not None else 0)
    if len(pad_values) >= 8:
        pad_top = pad_values[2]
        pad_left = pad_values[3]
        pad_bottom = pad_values[6]
        pad_right = pad_values[7]
    elif len(pad_values) >= 4:
        pad_top, pad_left, pad_bottom, pad_right = pad_values[:4]
    elif len(pad_values) == 2:
        pad_top = pad_bottom = pad_values[0]
        pad_left = pad_right = pad_values[1]
    else:
        pad_top = pad_bottom = pad_left = pad_right = 0
    auto_pad = str(attrs.get("auto_pad") or "").upper()
    if auto_pad in {"SAME_UPPER", "SAME_LOWER"}:
        def _calc(total_out: int, input_len: int, kernel_len: int, stride_len: int, dilation_len: int) -> int:
            effective = (kernel_len - 1) * dilation_len + 1
            return max((total_out - 1) * stride_len + effective - input_len, 0)

        total_pad_h = _calc(output_hw[0], input_hw[0], kernel[0], stride[0], dilations[0])
        total_pad_w = _calc(output_hw[1], input_hw[1], kernel[1], stride[1], dilations[1])
        if auto_pad == "SAME_LOWER":
            pad_bottom = total_pad_h // 2
            pad_top = total_pad_h - pad_bottom
            pad_right = total_pad_w // 2
            pad_left = total_pad_w - pad_right
        else:
            pad_top = total_pad_h // 2
            pad_bottom = total_pad_h - pad_top
            pad_left = total_pad_w // 2
            pad_right = total_pad_w - pad_left
    elif auto_pad == "VALID":
        pad_top = pad_bottom = pad_left = pad_right = 0
    return pad_top, pad_bottom, pad_left, pad_right


def _compute_maxpool_selected_indices(
    name: str,
    input_arr: Optional[np.ndarray],
    output_arr: Optional[np.ndarray],
    attrs: Dict[str, Any],
    logger=None,
) -> Optional[List[int]]:
    if input_arr is None or output_arr is None:
        return None
    try:
        input_nchw = np.asarray(input_arr, dtype=np.int64)
        output_nchw = np.asarray(output_arr, dtype=np.int64)
    except Exception:
        return None
    if input_nchw.ndim != 4 or output_nchw.ndim != 4:
        return None
    if input_nchw.shape[0] != output_nchw.shape[0] or input_nchw.shape[1] != output_nchw.shape[1]:
        return None
    batch, channels, in_h, in_w = map(int, input_nchw.shape)
    out_batch, out_channels, out_h, out_w = map(int, output_nchw.shape)
    if out_batch != batch or out_channels != channels:
        return None
    kernel = _resolve_pool_tuple(attrs, "kernel_shape", (1, 1))
    stride = _resolve_pool_tuple(attrs, "strides", (1, 1))
    dilations = _resolve_pool_tuple(attrs, "dilations", (1, 1))
    pads = _resolve_pool_padding(attrs, (in_h, in_w), (out_h, out_w), kernel, stride, dilations)
    kernel_area = kernel[0] * kernel[1]
    if kernel_area <= 0:
        return None
    neg_inf = -1 << 40
    selected: List[int] = []
    pad_top, _, pad_left, _ = pads
    for n in range(batch):
        for c in range(channels):
            for oh in range(out_h):
                for ow in range(out_w):
                    best_val = neg_inf
                    best_idx = 0
                    local = 0
                    for kh in range(kernel[0]):
                        ih = oh * stride[0] - pad_top + kh * dilations[0]
                        for kw in range(kernel[1]):
                            iw = ow * stride[1] - pad_left + kw * dilations[1]
                            val = neg_inf
                            if 0 <= ih < in_h and 0 <= iw < in_w:
                                val = int(input_nchw[n, c, ih, iw])
                            if val > best_val:
                                best_val = val
                                best_idx = local
                            local += 1
                    expected = int(output_nchw[n, c, oh, ow])
                    if best_val != expected and logger is not None:
                        logger.debug(
                            "[witness-debug] MaxPool %s mismatch at (n=%d c=%d oh=%d ow=%d): expected=%d best=%d",
                            name,
                            n,
                            c,
                            oh,
                            ow,
                            expected,
                            best_val,
                        )
                    selected.append(best_idx)
    return selected


def _maybe_attach_maxpool_metadata(
    layer: Dict[str, Any],
    input_quant_arr: Optional[np.ndarray],
    output_quant_arr: Optional[np.ndarray],
    attrs: Dict[str, Any],
    logger=None,
) -> None:
    layer_type = str(layer.get("type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in {"maxpool", "maxpool2d"}:
        return
    layer.setdefault("raw_input", list(layer.get("input") or []))
    layer.setdefault("raw_output", list(layer.get("output") or []))
    if layer.get("selected_indices"):
        return
    selected = _compute_maxpool_selected_indices(
        layer.get("name", "maxpool"),
        input_quant_arr,
        output_quant_arr,
        attrs,
        logger,
    )
    if selected:
        layer["selected_indices"] = selected


def _truncate_div_int(numerator: int, denom: int) -> int:
    if denom == 0:
        raise ZeroDivisionError("division by zero in integer elementwise op")
    if numerator == 0:
        return 0
    neg = (numerator < 0) ^ (denom < 0)
    quotient = abs(numerator) // abs(denom)
    return -quotient if neg else quotient


def _integerize_elementwise_outputs(
    op_type: str, operands: List[Optional[np.ndarray]], quant_scale: int
) -> Optional[List[int]]:
    if quant_scale <= 0:
        raise ValueError("quant_scale must be positive for integer elementwise ops")
    flattened: List[List[int]] = []
    for operand in operands:
        if operand is None:
            continue
        flat = operand.reshape(-1)
        flattened.append([int(v) for v in flat])
    if len(flattened) < 2:
        return None
    target_len = len(flattened[0])
    if any(len(vals) != target_len for vals in flattened):
        raise ValueError("elementwise operands length mismatch after broadcast")
    result = flattened[0][:]
    for operand_vals in flattened[1:]:
        for idx, rhs in enumerate(operand_vals):
            lhs = result[idx]
            if op_type == "Add":
                result[idx] = lhs + rhs
            elif op_type == "Sub":
                result[idx] = lhs - rhs
            elif op_type == "Mul":
                result[idx] = _truncate_div_int(lhs * rhs, quant_scale)
            elif op_type == "Div":
                result[idx] = _truncate_div_int(lhs * quant_scale, rhs)
            else:
                return None
    return result


def _quantize_tensor_np(tensor: Optional[Any], quant_scale: int, qmin: int, qmax: int) -> Optional[np.ndarray]:
    if tensor is None:
        return None
    arr = np.array(tensor)
    if arr.size == 0:
        return np.zeros((0,), dtype=np.int64)
    if np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.int64, copy=False)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int64, copy=False)
    arr = arr.astype(np.float64, copy=False)
    rounded = _round_away_from_zero(arr * float(quant_scale))
    clipped = np.clip(rounded, qmin, qmax)
    return clipped.astype(np.int64)


def _ensure_bias_int(array: Optional[Any], out_dim: int, weight_scale: int) -> np.ndarray:
    if array is None:
        return np.zeros(out_dim, dtype=np.int64)
    bias = np.array(array, dtype=np.float64).reshape(-1)
    if bias.size < out_dim:
        padded = np.zeros(out_dim, dtype=np.float64)
        padded[: bias.size] = bias
        bias = padded
    elif bias.size > out_dim:
        bias = bias[:out_dim]
    rounded = _round_away_from_zero(bias * float(weight_scale))
    return rounded.astype(np.int64)


def _normalize_onnx_tuple(values: Optional[List[int]], dims: int, default: int = 1) -> Tuple[int, int]:
    if not values:
        return (default, default) if dims == 2 else tuple([default] * dims)  # type: ignore[return-value]
    if len(values) >= dims:
        return tuple(int(values[i]) for i in range(dims))  # type: ignore[return-value]
    if len(values) == 1:
        return tuple([int(values[0])] * dims)  # type: ignore[return-value]
    padded = list(values) + [default] * (dims - len(values))
    return tuple(int(v) for v in padded)  # type: ignore[return-value]


def _parse_onnx_pads(values: Optional[List[int]], dims: int) -> Tuple[int, int, int, int]:
    if not values:
        return (0, 0, 0, 0)
    if len(values) >= 2 * dims:
        return (int(values[0]), int(values[1]), int(values[dims]), int(values[dims + 1]))
    if len(values) == 2:
        v0, v1 = int(values[0]), int(values[1])
        return (v0, v1, v0, v1)
    if len(values) == 1:
        v = int(values[0])
        return (v, v, v, v)
    return (0, 0, 0, 0)


def _integerize_conv_layer(
    input_int: Optional[np.ndarray],
    weight_tensor: Optional[Any],
    bias_tensor: Optional[Any],
    attrs: Dict[str, Any],
    output_shape: List[int],
    quant_scale: int,
    weight_scale: int,
) -> Optional[List[int]]:
    if input_int is None or weight_tensor is None or not output_shape:
        return None
    if input_int.ndim != 4:
        return None
    if input_int.shape[0] != 1:
        return None
    weight = np.array(weight_tensor, dtype=np.float64)
    if weight.ndim != 4:
        return None
    out_channels, channels_per_group, kernel_h, kernel_w = weight.shape
    pad_top, pad_left, pad_bottom, pad_right = _parse_onnx_pads(attrs.get("pads"), 2)
    stride_h, stride_w = _normalize_onnx_tuple(attrs.get("strides"), 2, 1)
    dilation_h, dilation_w = _normalize_onnx_tuple(attrs.get("dilations"), 2, 1)
    groups = int(attrs.get("group", attrs.get("groups", 1)) or 1)
    if groups <= 0 or out_channels % groups != 0:
        return None
    in_channels_total = input_int.shape[1]
    if in_channels_total % groups != 0:
        return None
    channels_per_group_input = in_channels_total // groups
    if channels_per_group_input != channels_per_group:
        return None
    out_h = output_shape[2] if len(output_shape) > 2 else None
    out_w = output_shape[3] if len(output_shape) > 3 else None
    if out_h is None or out_w is None:
        return None
    weight_int = _round_away_from_zero(weight * float(weight_scale)).astype(np.int64)
    bias_int = _ensure_bias_int(bias_tensor, out_channels, weight_scale)
    results: List[int] = []
    out_channels_per_group = out_channels // groups
    in_h = input_int.shape[2]
    in_w = input_int.shape[3]
    for oc in range(out_channels):
        group_idx = oc // out_channels_per_group if out_channels_per_group else 0
        channel_offset = group_idx * channels_per_group_input
        bias_val = int(bias_int[oc]) if oc < bias_int.shape[0] else 0
        kernel = weight_int[oc]
        for oh in range(out_h):
            base_h = oh * stride_h - pad_top
            for ow in range(out_w):
                base_w = ow * stride_w - pad_left
                acc = 0
                for ic in range(channels_per_group_input):
                    in_channel = channel_offset + ic
                    if in_channel >= in_channels_total:
                        continue
                    for kh in range(kernel_h):
                        ih = base_h + kh * dilation_h
                        if ih < 0 or ih >= in_h:
                            continue
                        for kw in range(kernel_w):
                            iw = base_w + kw * dilation_w
                            if iw < 0 or iw >= in_w:
                                continue
                            inp_val = int(input_int[0, in_channel, ih, iw])
                            weight_val = int(kernel[ic, kh, kw])
                            acc += inp_val * weight_val
                numerator = acc + bias_val * quant_scale
                raw, _ = _round_div_nearest_int(numerator, weight_scale)
                results.append(int(raw))
    expected_len = int(np.prod(output_shape)) if output_shape else 0
    if expected_len and len(results) != expected_len:
        return None
    return results


def _integerize_gemm_layer(
    input_int: Optional[np.ndarray],
    resolved_inputs: List[Optional[np.ndarray]],
    attrs: Dict[str, Any],
    output_shape: List[int],
    quant_scale: int,
    weight_scale: int,
) -> Optional[List[int]]:
    if input_int is None or input_int.size == 0:
        return None
    weight_tensor = resolved_inputs[1] if len(resolved_inputs) > 1 else None
    if weight_tensor is None:
        return None
    alpha = float(attrs.get("alpha", 1.0))
    beta = float(attrs.get("beta", 1.0))
    trans_a = int(attrs.get("transA", 0) or 0)
    trans_b = int(attrs.get("transB", 0) or 0)
    if trans_a != 0 or alpha != 1.0:
        return None
    if beta not in (0.0, 1.0):
        return None
    weight = np.array(weight_tensor, dtype=np.float64)
    weight_rows = weight if trans_b else weight.T
    if weight_rows.ndim != 2:
        return None
    batch = input_int.shape[0] if input_int.ndim > 1 else 1
    if batch != 1:
        return None
    input_vec = input_int.reshape(1, -1)
    in_dim = input_vec.shape[1]
    if weight_rows.shape[1] != in_dim:
        return None
    out_dim = weight_rows.shape[0]
    bias_tensor = resolved_inputs[2] if len(resolved_inputs) > 2 else None
    bias_int = _ensure_bias_int(bias_tensor if beta != 0 else None, out_dim, weight_scale)
    weight_int = _round_away_from_zero(weight_rows * float(weight_scale)).astype(np.int64)
    results: List[int] = []
    for oc in range(out_dim):
        acc = int(np.dot(weight_int[oc], input_vec[0]))
        numerator = acc + int(bias_int[oc]) * quant_scale
        raw, _ = _round_div_nearest_int(numerator, weight_scale)
        results.append(int(raw))
    expected_len = int(np.prod(output_shape)) if output_shape else out_dim
    if expected_len and len(results) != expected_len:
        return None
    return results


def _np_broadcast_to(value: Optional[np.ndarray], target_shape: Tuple[int, ...]) -> Optional[np.ndarray]:
    if value is None or target_shape is None:
        return value
    arr = np.asarray(value)
    if arr.shape == tuple(target_shape):
        return arr
    try:
        return np.broadcast_to(arr, target_shape)
    except ValueError:
        return arr


def _np_to_list(value: Optional[np.ndarray]) -> Optional[List[float]]:
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size == 0:
        return []
    return arr.astype(np.float32).flatten().tolist()


def _sanitize_instance_norm_variance(
    var: np.ndarray, epsilon: float, quant_scale: Optional[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    eps_value = float(epsilon) if epsilon is not None else 1e-5
    if eps_value <= 0.0:
        eps_value = 1e-5
    weight_scale = float(_weight_scale_from_env())
    scale_floor = 1.0 / weight_scale if weight_scale > 0 else 0.0
    min_positive = max(eps_value, scale_floor)
    if quant_scale is None or quant_scale <= 0:
        safe_var = np.maximum(var, 0.0)
    else:
        scale = float(quant_scale) * float(quant_scale)
        scaled = np.round(var * scale)
        scaled[scaled < 0] = 0.0
        safe_var = scaled / scale if scale > 0 else np.maximum(var, 0.0)
    var_clamped = np.maximum(safe_var, min_positive)
    var_eps = np.maximum(var_clamped + eps_value, min_positive)
    sqrt_var = np.sqrt(var_eps)
    fallback = math.sqrt(max(min_positive, eps_value))
    sqrt_var = np.where(sqrt_var > 0, sqrt_var, fallback)
    inv_std = np.zeros_like(sqrt_var)
    positive = sqrt_var > 0
    inv_std[positive] = 1.0 / sqrt_var[positive]
    inv_std[~positive] = 1.0 / fallback if fallback > 0 else 1.0
    return var_clamped, var_eps, sqrt_var, inv_std


def _instance_norm_stats(
    array: Optional[np.ndarray], epsilon: float, quant_scale: Optional[int]
) -> Dict[str, List[float]]:
    stats: Dict[str, List[float]] = {}
    if array is None:
        return stats
    data = np.asarray(array, dtype=np.float32)
    if data.ndim < 2:
        return stats
    batch = data.shape[0]
    channels = data.shape[1]
    spatial = int(np.prod(data.shape[2:])) if data.ndim > 2 else 1
    if spatial <= 0 or channels <= 0 or batch <= 0:
        return stats
    quant_scale_int = int(quant_scale or 0)
    quantized_view: Optional[np.ndarray] = None
    if quant_scale_int > 0:
        scale = float(quant_scale_int)
        quantized = np.rint(data * scale).astype(np.int64)
        quantized_view = quantized.reshape(batch, channels, spatial)
        data = quantized_view.astype(np.float32) / scale
    reshaped = data.reshape(batch, channels, spatial)
    mean = reshaped.mean(axis=2)
    var = reshaped.var(axis=2)
    var, var_eps, sqrt_var, inv_std = _sanitize_instance_norm_variance(
        var, epsilon, quant_scale
    )
    if batch > 1:
        mean = mean[0:1]
        var = var[0:1]
        var_eps = var_eps[0:1]
        inv_std = inv_std[0:1]
        sqrt_var = sqrt_var[0:1]
    flat_mean = _np_to_list(mean.reshape(-1)) or []
    flat_var = _np_to_list(var.reshape(-1)) or []
    flat_var_eps = _np_to_list(var_eps.reshape(-1)) or []
    flat_inv = _np_to_list(inv_std.reshape(-1)) or []
    flat_sqrt = _np_to_list(sqrt_var.reshape(-1)) or []
    stats["channel_mean"] = flat_mean
    stats["channel_var"] = flat_var
    stats["channel_inv_std"] = flat_inv
    stats["channel_var_eps"] = flat_var_eps
    stats["channel_sqrt_var_eps"] = flat_sqrt
    if quantized_view is not None:
        channel_sum = quantized_view.sum(axis=2).reshape(-1).astype(np.int64)
        channel_sum_sq = (quantized_view.astype(np.int64) ** 2).sum(axis=2).reshape(-1).astype(np.int64)
        stats["channel_sum_quantized"] = channel_sum.tolist()
        stats["channel_sum_sq_quantized"] = channel_sum_sq.tolist()
    stats["channel_inv_var_eps"] = [
        0.0 if math.isclose(val, 0.0) else 1.0 / (val * val) for val in flat_inv
    ]
    stats["running_mean"] = flat_mean
    stats["running_var"] = flat_var
    return stats


def _infer_total_outputs_from_shape(
    shape: Optional[Tuple[int, ...]],
) -> Optional[int]:
    if not shape:
        return None
    total = 1
    for dim in shape:
        if dim is None:
            return None
        try:
            value = int(dim)
        except (TypeError, ValueError):
            return None
        if value <= 0:
            return None
        total *= value
    return total


def _attach_instance_norm_affine_attrs(
    layer: Dict[str, Any],
    attrs: Dict[str, Any],
    output_shape: Optional[Tuple[int, ...]],
    logger=None,
) -> None:
    channel_mean = attrs.get("channel_mean") or []
    channel_inv_std = attrs.get("channel_inv_std") or []
    if not channel_mean or not channel_inv_std:
        return
    channels = len(channel_mean)
    if channels == 0 or len(channel_inv_std) != channels:
        return

    gamma_raw = attrs.get("gamma")
    beta_raw = attrs.get("beta")
    if isinstance(gamma_raw, list) and len(gamma_raw) == channels:
        gamma = [float(val) for val in gamma_raw]
    else:
        gamma = [1.0] * channels
    if isinstance(beta_raw, list) and len(beta_raw) == channels:
        beta = [float(val) for val in beta_raw]
    else:
        beta = [0.0] * channels

    total_outputs = 0
    outputs = layer.get("output")
    if isinstance(outputs, list):
        total_outputs = len(outputs)
    if total_outputs == 0:
        inferred = _infer_total_outputs_from_shape(output_shape)
        if inferred is not None:
            total_outputs = inferred
    if total_outputs <= 0 or total_outputs % channels != 0:
        if logger:
            logger.debug(
                "InstanceNorm %s total_outputs(%s) 与通道数(%s)不匹配，跳过 affine 记录",
                layer.get("name"),
                total_outputs,
                channels,
            )
        return

    channel_size = total_outputs // channels
    scale_entries: List[float] = []
    shift_entries: List[float] = []
    for idx in range(channels):
        mean_val = float(channel_mean[idx])
        inv_std_val = float(channel_inv_std[idx])
        scale_val = float(gamma[idx]) * inv_std_val
        shift_val = float(beta[idx]) - mean_val * scale_val
        scale_entries.extend([scale_val] * channel_size)
        shift_entries.extend([shift_val] * channel_size)

    if len(scale_entries) != total_outputs or len(shift_entries) != total_outputs:
        return
    attrs["channel_scale"] = scale_entries
    attrs["channel_shift"] = shift_entries


class ONNXWitnessGenerator:
    """使用 ONNX Runtime 生成完整的推理 witness"""

    def __init__(self, onnx_path: str, logger=None, mode: str = "default"):
        if not HAS_ONNX:
            raise RuntimeError("ONNX Runtime is required but not installed")

        self.onnx_path = onnx_path
        self.logger = logger or logging.getLogger(__name__)
        self.mode = mode or "default"
        self._proxy_skip_ops = PROXYZK_SKIP_OPS if self.mode == "proxyzk" else set()
        self.debug_layer_patterns = list(WITNESS_DEBUG_LAYERS)
        self.debug_layer_limit = WITNESS_DEBUG_LIMIT
        force_elementwise_env = _parse_optional_bool_env("PROXYZK_FORCE_ELEMENTWISE_INTEGER")
        if force_elementwise_env is None:
            # 默认强制整数化元素级算子以吻合 ProxyZK 电路
            self.force_integer_elementwise = True
        else:
            self.force_integer_elementwise = force_elementwise_env

        # 加载 ONNX 模型并构建包含所有中间输出的图
        self.model = onnx.load(onnx_path)
        self.original_output_names = [output.name for output in self.model.graph.output]
        self.augmented_model = self._augment_model_outputs(self.model)
        self.type_map = self._build_value_info_type_map(self.augmented_model)
        self.graph = self.augmented_model.graph

        # 创建 session（一次运行即可拿到所有中间输出）
        self._prepare_session()

    def _build_value_info_type_map(self, model: onnx.ModelProto) -> Dict[str, Tuple[int, List[Optional[int]]]]:
        type_map: Dict[str, Tuple[int, List[Optional[int]]]] = {}

        def _register(value_info: onnx.ValueInfoProto):
            if not value_info.name:
                return
            tensor_type = value_info.type.tensor_type
            elem_type = tensor_type.elem_type or onnx.TensorProto.UNDEFINED
            dims: List[Optional[int]] = []
            if tensor_type.HasField("shape"):
                for dim in tensor_type.shape.dim:
                    if dim.HasField("dim_value"):
                        dims.append(dim.dim_value)
                    else:
                        dims.append(None)
            type_map[value_info.name] = (elem_type, dims)

        for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
            if vi.type.HasField("tensor_type"):
                _register(vi)

        return type_map

    def _augment_model_outputs(self, model: onnx.ModelProto) -> onnx.ModelProto:
        augmented = onnx.ModelProto()
        augmented.CopyFrom(model)
        existing = {output.name for output in augmented.graph.output}
        try:
            inferred = onnx.shape_inference.infer_shapes(model)
        except Exception:
            inferred = None
        base = inferred or model
        type_map = self._build_value_info_type_map(base)

        def _guess_dtype(op_type: str) -> int:
            special = {
                "Shape": onnx.TensorProto.INT64,
                "Size": onnx.TensorProto.INT64,
                "NonZero": onnx.TensorProto.INT64,
                "ArgMax": onnx.TensorProto.INT64,
                "ArgMin": onnx.TensorProto.INT64,
            }
            return special.get(op_type, onnx.TensorProto.FLOAT)

        for node in augmented.graph.node:
            for out_name in node.output:
                if not out_name or out_name in existing:
                    continue
                elem_type, dims = type_map.get(out_name, (onnx.TensorProto.UNDEFINED, []))
                if elem_type in (onnx.TensorProto.UNDEFINED, None, 0):
                    elem_type = _guess_dtype(node.op_type)
                value_info = onnx.helper.make_tensor_value_info(out_name, elem_type, dims if dims else None)
                augmented.graph.output.append(value_info)
                existing.add(out_name)

        return augmented

    def _prepare_session(self):
        """准备ONNX Runtime session"""
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3  # 减少日志输出

        self.session = ort.InferenceSession(
            self.augmented_model.SerializeToString(),
            sess_options,
            providers=['CPUExecutionProvider']
        )
        self.output_names = [output.name for output in self.session.get_outputs()]

        self.logger.info(f"ONNX模型加载成功: {len(self.graph.node)} 个节点")

    def _should_debug_layer(self, layer_name: Optional[str], op_type: Optional[str]) -> bool:
        if not self.debug_layer_patterns:
            return False
        name_norm = (layer_name or "").strip()
        op_norm = (op_type or "").strip()
        for pattern in self.debug_layer_patterns:
            lowered = pattern.lower()
            if lowered == "*":
                return True
            if lowered == name_norm.lower():
                return True
            if lowered == op_norm.lower():
                return True
            if lowered and lowered in name_norm.lower():
                return True
        return False

    def _log_layer_preview(
        self,
        layer_name: str,
        op_type: str,
        tensor: Optional[Any],
        quant_scale: int,
        qmin: int,
        qmax: int,
    ) -> None:
        if tensor is None:
            self.logger.warning("[witness-debug] %s(%s) 没有可用输出", layer_name, op_type)
            return
        arr = np.asarray(tensor, dtype=np.float32).flatten()
        if arr.size == 0:
            self.logger.warning("[witness-debug] %s(%s) 输出为空", layer_name, op_type)
            return
        limit = min(self.debug_layer_limit, arr.size)
        preview_float = arr[:limit].tolist()
        rounded_preview = _round_away_from_zero(arr[:limit] * float(quant_scale))
        preview_quant = (
            np.clip(rounded_preview, qmin, qmax)
            .astype(np.int32)
            .tolist()
        )
        self.logger.info(
            "[witness-debug] %s(%s) 前 %d 个输出: float=%s | quantized=%s",
            layer_name,
            op_type,
            limit,
            preview_float,
            preview_quant,
        )

    def _zeros_like_value(self, value_name: Optional[str]) -> Optional[np.ndarray]:
        if not value_name:
            return None
        elem_type, dims = self.type_map.get(value_name, (onnx.TensorProto.FLOAT, []))
        shape = [int(dim) if isinstance(dim, int) and dim > 0 else 1 for dim in dims] or [1]
        dtype = np.float32
        if elem_type in INT_TENSOR_TYPES or elem_type in BOOL_TENSOR_TYPES:
            dtype = np.int64
        return np.zeros(shape, dtype=dtype)

    def _serialize_tensor(self, tensor: Optional[Any], quant_scale: int, qmin: int, qmax: int) -> List[int]:
        arr = _quantize_tensor_np(tensor, quant_scale, qmin, qmax)
        if arr is None:
            return []
        return arr.flatten().tolist()

    def generate_witness(
            self,
            input_data: np.ndarray,
            output_path: str,
            quant_scale: int = 1024
    ) -> Dict[str, Any]:
        """
        生成完整的 witness 文件

        使用简化方法：执行一次推理获取最终输出，
        然后逐节点构建 witness（跳过无法处理的节点）
        """
        output_path_obj = Path(output_path)
        qmin, qmax = -32768, 32767
        weight_scale = _weight_scale_from_env()

        # 1. 执行推理获取所有输出（包含中间张量）
        input_name = self.session.get_inputs()[0].name
        try:
            ort_outputs = self.session.run(self.output_names, {input_name: input_data})
        except Exception as e:
            self.logger.error(f"ONNX推理失败: {e}")
            raise

        # 2. 构建张量映射
        value_map = {input_name: input_data}
        for init in self.graph.initializer:
            value_map[init.name] = onnx.numpy_helper.to_array(init)
        for name, value in zip(self.output_names, ort_outputs):
            value_map[name] = value

        # 模型最终输出
        model_output = None
        for out_name in self.original_output_names:
            if out_name in value_map:
                model_output = value_map[out_name]
                break
        if model_output is None:
            raise RuntimeError("无法获取模型最终输出")

        # 3. 遍历节点生成层信息
        layers = []

        if CONV_TILE_CONFIG.enabled:
            filter_desc = (
                "*"
                if not CONV_TILE_CONFIG.layer_filter
                else ",".join(CONV_TILE_CONFIG.layer_filter)
            )
            self.logger.info(
                "[tile] 启用 Conv tile 输出: size=%dx%d stride=%dx%d (filter=%s)",
                CONV_TILE_CONFIG.tile_h,
                CONV_TILE_CONFIG.tile_w,
                CONV_TILE_CONFIG.stride_h,
                CONV_TILE_CONFIG.stride_w,
                filter_desc,
            )

        placeholder_records: List[str] = []
        skip_records: List[str] = []

        for idx, node in enumerate(self.graph.node):
            op_type = node.op_type
            node_name = node.name or f"{op_type}_{idx}"
            skip_reason: Optional[str] = None
            placeholder_flags: List[str] = []
            attrs: Dict[str, Any] = {}
            try:
                attrs = self._extract_node_attributes(node)

                resolved_inputs: List[Optional[np.ndarray]] = []
                input_shapes: List[List[int]] = []
                for inp_name in node.input:
                    if not inp_name:
                        resolved_inputs.append(None)
                        input_shapes.append([])
                        continue
                    tensor = value_map.get(inp_name)
                    if tensor is None:
                        tensor = self._zeros_like_value(inp_name)
                        if tensor is not None:
                            value_map[inp_name] = tensor
                            placeholder_flags.append(f"input:{inp_name}")
                    resolved_inputs.append(tensor)
                    if tensor is not None and hasattr(tensor, 'shape'):
                        input_shapes.append(list(tensor.shape))
                    else:
                        input_shapes.append([])

                primary_output = node.output[0] if node.output else None
                node_output = value_map.get(primary_output) if primary_output else None

                if op_type == "Constant" and node.attribute:
                    const_value = None
                    for attr in node.attribute:
                        if attr.name == "value" and attr.HasField("t"):
                            const_value = onnx.numpy_helper.to_array(attr.t)
                            break
                    if const_value is not None and primary_output:
                        node_output = const_value
                        value_map[primary_output] = const_value

                if node_output is None and primary_output:
                    node_output = self._zeros_like_value(primary_output)
                    if node_output is not None:
                        value_map[primary_output] = node_output
                        placeholder_flags.append(f"output:{primary_output}")

                first_input = None
                first_input_idx: Optional[int] = None
                for inp_idx, tensor in enumerate(resolved_inputs):
                    if tensor is not None:
                        first_input = tensor
                        first_input_idx = inp_idx
                        break
                if first_input is None and resolved_inputs and node.input:
                    fallback = self._zeros_like_value(node.input[0])
                    if fallback is not None:
                        first_input = fallback
                        first_input_idx = 0
                        placeholder_flags.append(f"input:{node.input[0]}(synthetic)")

                output_shape_tuple = tuple(node_output.shape) if hasattr(node_output, "shape") else None
                if node_output is not None and op_type in PROXYZK_ELEMENTWISE_OPS and output_shape_tuple:
                    for i, tensor in enumerate(resolved_inputs):
                        if tensor is None:
                            continue
                        resolved_inputs[i] = _np_broadcast_to(tensor, output_shape_tuple)
                    if first_input_idx is not None and first_input_idx < len(resolved_inputs):
                        first_input = resolved_inputs[first_input_idx]
                    elif resolved_inputs:
                        first_input = resolved_inputs[0]
                        first_input_idx = 0

                if self.force_integer_elementwise and op_type in PROXYZK_ELEMENTWISE_OPS:
                    if first_input is None or node_output is None:
                        raise ValueError(f"ProxyZK 模式下元素级算子 {node.name or op_type} 输入/输出缺失")
                    if np.prod(first_input.shape) != np.prod(node_output.shape):
                        raise ValueError(
                            f"ProxyZK 元素级算子 {node.name or op_type} 输入/输出长度不一致: {first_input.shape} vs {node_output.shape}"
                        )

                if self.mode == "proxyzk" and op_type in self._proxy_skip_ops:
                    skip_reason = "proxy_skip_op"

                if self._should_debug_layer(node_name, op_type):
                    self._log_layer_preview(node_name, op_type, node_output, quant_scale, qmin, qmax)

                operand_quants: List[Optional[np.ndarray]] = [None] * len(resolved_inputs)
                input_quant_arr: Optional[np.ndarray] = None
                for inp_index, tensor in enumerate(resolved_inputs):
                    if tensor is None:
                        continue
                    tensor_quant = _quantize_tensor_np(tensor, quant_scale, qmin, qmax)
                    operand_quants[inp_index] = tensor_quant
                    if (
                        first_input is not None
                        and first_input_idx is not None
                        and inp_index == first_input_idx
                    ):
                        input_quant_arr = tensor_quant
                if input_quant_arr is None and first_input is not None:
                    input_quant_arr = _quantize_tensor_np(first_input, quant_scale, qmin, qmax)

                input_quantized = (
                    input_quant_arr.flatten().tolist() if input_quant_arr is not None else []
                )
                output_quant_arr = _quantize_tensor_np(node_output, quant_scale, qmin, qmax)
                output_quantized = (
                    output_quant_arr.flatten().tolist() if output_quant_arr is not None else []
                )

                extra_inputs_meta: List[Dict[str, Any]] = []
                for inp_index in range(1, len(resolved_inputs)):
                    tensor = resolved_inputs[inp_index]
                    if tensor is None:
                        continue
                    shape = list(tensor.shape) if hasattr(tensor, "shape") else []
                    tensor_quant = operand_quants[inp_index]
                    tensor_float: Optional[List[float]] = None
                    if hasattr(tensor, "reshape"):
                        try:
                            tensor_float = (
                                np.asarray(tensor, dtype=np.float64)
                                .reshape(-1)
                                .tolist()
                            )
                        except Exception:  # noqa: BLE001
                            tensor_float = None
                    entry: Dict[str, Any] = {
                        "index": inp_index,
                        "shape": shape,
                    }
                    if tensor_quant is not None:
                        entry["quantized"] = (
                            np.asarray(tensor_quant, dtype=np.int64)
                            .reshape(-1)
                            .tolist()
                        )
                    if tensor_float is not None:
                        entry["float"] = tensor_float
                    extra_inputs_meta.append(entry)

                layer = {
                    "name": node_name,
                    "type": op_type,
                    "input_shape": input_shapes[0] if input_shapes else [],
                    "output_shape": list(node_output.shape) if hasattr(node_output, 'shape') else [],
                    "input": input_quantized,
                    "output": output_quantized,
                    "attrs": attrs,
                }
                if "raw_input" not in layer or not isinstance(layer.get("raw_input"), list):
                    layer["raw_input"] = list(input_quantized)
                if "raw_output" not in layer or not isinstance(layer.get("raw_output"), list):
                    layer["raw_output"] = list(output_quantized)
                if extra_inputs_meta:
                    layer["attrs"] = dict(layer["attrs"])
                    layer["attrs"]["extra_inputs"] = extra_inputs_meta
                if placeholder_flags:
                    layer["attrs"] = dict(layer["attrs"])
                    layer["attrs"]["placeholders"] = placeholder_flags
                    placeholder_records.append(f"{layer['name']}: {', '.join(placeholder_flags)}")

                attrs_with_scales = dict(layer.get("attrs") or {})
                attrs_with_scales.setdefault("quant_scale", int(quant_scale))
                attrs_with_scales.setdefault("weight_scale", int(weight_scale))
                layer["attrs"] = attrs_with_scales

                if (
                    op_type in VIEW_LAYER_TYPES
                    and layer["input"]
                    and len(layer["input"]) == len(layer["output"])
                ):
                    layer = dict(layer)
                    attrs_view = dict(layer.get("attrs") or {})
                    attrs_view["quant_passthrough"] = True
                    layer["attrs"] = attrs_view
                    layer["output"] = list(layer["input"])
                    output_quant_arr = np.array(layer["output"], dtype=np.int64)

                integer_output: Optional[List[int]] = None
                if op_type == "Conv":
                    weight_tensor = resolved_inputs[1] if len(resolved_inputs) > 1 else None
                    bias_tensor = resolved_inputs[2] if len(resolved_inputs) > 2 else None
                    integer_output = _integerize_conv_layer(
                        input_quant_arr,
                        weight_tensor,
                        bias_tensor,
                        layer["attrs"],
                        layer["output_shape"],
                        quant_scale,
                        weight_scale,
                    )
                elif op_type in {"Gemm", "MatMul"}:
                    integer_output = _integerize_gemm_layer(
                        input_quant_arr,
                        resolved_inputs,
                        layer["attrs"],
                        layer["output_shape"],
                        quant_scale,
                        weight_scale,
                    )
                if integer_output is not None:
                    layer = dict(layer)
                    attrs_int = dict(layer.get("attrs") or {})
                    attrs_int["integer_pipeline"] = True
                    layer["attrs"] = attrs_int
                    layer["output"] = integer_output
                    layer["raw_output"] = list(integer_output)
                    if primary_output and output_shape_tuple:
                        try:
                            override = (
                                np.array(integer_output, dtype=np.float64).reshape(output_shape_tuple)
                                / float(quant_scale)
                            )
                            node_output = override
                            value_map[primary_output] = override
                        except Exception as exc:
                            self.logger.warning(
                                "整数化 Conv/Gemm 输出 reshape 失败 (%s): %s",
                                layer["name"],
                                exc,
                            )

                integer_elementwise: Optional[List[int]] = None
                if (
                    self.force_integer_elementwise
                    and op_type in PROXYZK_ELEMENTWISE_OPS
                    and operand_quants
                ):
                    try:
                        integer_elementwise = _integerize_elementwise_outputs(
                            op_type, operand_quants, quant_scale
                        )
                    except ZeroDivisionError as exc:
                        raise ValueError(
                            f"元素级算子 {layer['name']} 出现除零: {exc}"
                        ) from exc
                    except ValueError as exc:
                        self.logger.warning(
                            "元素级算子 %s 无法整数化: %s", layer["name"], exc
                        )
                if integer_elementwise is not None:
                    layer = dict(layer)
                    attrs_int = dict(layer.get("attrs") or {})
                    attrs_int["integer_pipeline"] = True
                    attrs_int["integer_pipeline_kind"] = "elementwise"
                    layer["attrs"] = attrs_int
                    layer["output"] = integer_elementwise
                    layer["raw_output"] = list(integer_elementwise)
                    if primary_output and output_shape_tuple:
                        override = (
                            np.array(integer_elementwise, dtype=np.float64).reshape(output_shape_tuple)
                            / float(quant_scale)
                        )
                        node_output = override
                        value_map[primary_output] = override

                if op_type == "MaxPool":
                    _maybe_attach_maxpool_metadata(
                        layer,
                        input_quant_arr,
                        output_quant_arr,
                        layer.get("attrs") or {},
                        logger=self.logger,
                    )

                tile_attached = _maybe_attach_conv_tiles(layer, logger=self.logger)
                if not tile_attached:
                    tile_attached = _maybe_attach_generic_spatial_tiles(layer, op_type)
                if not tile_attached:
                    _maybe_attach_chunk_plan(layer, op_type)

                if op_type == "InstanceNormalization":
                    inst_attrs = dict(layer["attrs"])
                    epsilon_val = inst_attrs.get("epsilon")
                    if epsilon_val is None:
                        epsilon_attr = next((attr for attr in node.attribute if attr.name == "epsilon"), None)
                        epsilon_val = float(epsilon_attr.f) if epsilon_attr is not None else 1e-5
                        inst_attrs["epsilon"] = epsilon_val
                    if len(resolved_inputs) > 1:
                        gamma_list = _np_to_list(resolved_inputs[1])
                        if gamma_list is not None:
                            inst_attrs["gamma"] = gamma_list
                    if len(resolved_inputs) > 2:
                        beta_list = _np_to_list(resolved_inputs[2])
                        if beta_list is not None:
                            inst_attrs["beta"] = beta_list
                    stats = _instance_norm_stats(
                        first_input if first_input is not None else resolved_inputs[0],
                        float(epsilon_val),
                        quant_scale,
                    )
                    if stats:
                        inst_attrs.update(stats)
                    _attach_instance_norm_affine_attrs(
                        layer,
                        inst_attrs,
                        output_shape_tuple,
                        logger=self.logger,
                    )
                    layer["attrs"] = inst_attrs


            except Exception as e:
                if self.logger.level <= logging.DEBUG:
                    self.logger.debug(f"跳过节点 {node.name or node.op_type}: {e}")
                else:
                    self.logger.warning(f"跳过节点 {node.name or node.op_type}: {e}")
                attrs = {
                    "error": str(e),
                }
                if placeholder_flags:
                    attrs["placeholders"] = placeholder_flags
                layer = {
                    "name": node_name,
                    "type": node.op_type,
                    "input_shape": [],
                    "output_shape": [],
                    "input": [],
                    "output": [],
                    "attrs": attrs,
                }
                skip_reason = skip_reason or f"error:{e.__class__.__name__}"
            if skip_reason:
                attrs = dict(layer.get("attrs") or {})
                attrs["skipped"] = True
                attrs.setdefault("skip_reason", skip_reason)
                layer["attrs"] = attrs
                skip_records.append(f"{node_name}({op_type}) -> {skip_reason}")
            chunked_layers = _maybe_expand_layer_chunks(layer, logger=self.logger)
            layers.extend(chunked_layers)

        # 4. 量化模型输入输出
        model_input_arr = _quantize_tensor_np(input_data, quant_scale, qmin, qmax)
        model_input_q = (
            model_input_arr.flatten().tolist() if model_input_arr is not None else []
        )

        model_output_arr = _quantize_tensor_np(model_output, quant_scale, qmin, qmax)
        model_output_q = (
            model_output_arr.flatten().tolist() if model_output_arr is not None else []
        )

        # 5. 构建完整 witness
        witness_data = {
            "version": 3,
            "scale_tag": "onnx_runtime",
            "precision_bits": 16,
            "quant_scale": quant_scale,
            "weight_scale": weight_scale,
            "layers": layers,
            "model_input": {
                "shape": list(input_data.shape),
                "quantized": model_input_q
            },
            "model_output": {
                "shape": list(model_output.shape),
                "quantized": model_output_q
            },
            "metadata": {
                "onnx_model": self.onnx_path,
                "num_nodes": len(self.graph.node),
                "num_layers_captured": len(layers),
                "placeholders": placeholder_records,
                "skipped_layers": skip_records,
                "mode": self.mode,
                "ops_summary": _ops_summary(layers),
                "stage_spec_env": _stage_spec_env_snapshot(),
            }
        }

        stage_spec_path = emit_stage_spec_for_witness(output_path_obj, layers, logger=self.logger)
        if stage_spec_path is not None:
            metadata = witness_data.setdefault("metadata", {})
            metadata["stage_spec"] = relative_stage_spec_path(stage_spec_path, output_path_obj)

        # 6. 保存到文件
        with open(output_path_obj, 'w', encoding='utf-8') as f:
            json.dump(witness_data, f, indent=2, ensure_ascii=False)

        self.logger.info(
            f"✅ ONNX Witness 生成完成: {output_path}\n"
            f"  捕获层数: {len(layers)}/{len(self.graph.node)}"
        )

        return witness_data

    def _extract_node_attributes(self, node: onnx.NodeProto) -> Dict[str, Any]:
        """提取 ONNX 节点的属性"""
        attrs = {}

        for attr in node.attribute:
            if attr.HasField("f"):
                attrs[attr.name] = float(attr.f)
            elif attr.HasField("i"):
                attrs[attr.name] = int(attr.i)
            elif attr.HasField("s"):
                attrs[attr.name] = attr.s.decode('utf-8')
            elif attr.HasField("t"):
                attrs[attr.name] = onnx.numpy_helper.to_array(attr.t).tolist()
            elif len(attr.ints) > 0:
                attrs[attr.name] = list(attr.ints)
            elif len(attr.floats) > 0:
                attrs[attr.name] = list(attr.floats)
            elif len(attr.strings) > 0:
                attrs[attr.name] = [s.decode('utf-8') for s in attr.strings]

        return attrs


def generate_onnx_witness(
        onnx_path: str,
        input_data: np.ndarray,
        output_path: str,
        quant_scale: int = 1024,
        logger=None,
        mode: str = "default"
) -> Dict[str, Any]:
    """
    便捷函数：从 ONNX 模型生成 witness

    Args:
        onnx_path: ONNX 模型路径
        input_data: 输入数据
        output_path: 输出路径
        quant_scale: 量化缩放因子
        logger: 日志记录器

    Returns:
        witness_data: 生成的 witness 数据
    """
    generator = ONNXWitnessGenerator(onnx_path, logger, mode=mode)
    return generator.generate_witness(input_data, output_path, quant_scale)


_MODEL_FILE_PATTERN = re.compile(
    r"model_client(?P<client>\d+)_round(?P<round>\d+)\.onnx$",
    re.IGNORECASE
)


def _resolve_path(path_like: Optional[str]) -> Optional[Path]:
    if not path_like:
        return None
    return Path(path_like).expanduser().resolve()


def _infer_neighbor_paths(onnx_path: Path) -> Dict[str, Optional[Path]]:
    """
    根据 ONNX 文件名（model_client{c}_round{r}.onnx）推断 input/inference 文件路径
    """
    match = _MODEL_FILE_PATTERN.search(onnx_path.name)
    if not match:
        return {"input": None, "output": None}

    client_id = match.group("client")
    round_id = match.group("round")
    proof_dir = onnx_path.parent

    input_candidates = [
        proof_dir / f"input_client{client_id}_round{round_id}.json",
        proof_dir / f"input_client{client_id}_round{round_id}.npy",
        proof_dir / f"input_client{client_id}_round{round_id}.npz",
    ]
    inferred_input = next((p for p in input_candidates if p.exists()), None)
    inferred_output = proof_dir / f"inference_client{client_id}_round{round_id}.json"

    return {"input": inferred_input, "output": inferred_output}


def _normalize_shape(shape_list: Optional[List[int]]) -> Optional[Tuple[int, ...]]:
    if not shape_list:
        return None
    if any(dim <= 0 for dim in shape_list):
        raise ValueError("--input-shape 必须是正整数，且各维度乘积需匹配输入元素个数")
    return tuple(shape_list)


def _deduce_shape(total_size: int, expected_shape: List[Any], override: Optional[Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
    """
    根据 ONNX 输入的形状信息推断真实形状
    """
    if override:
        expected_total = int(np.prod(list(override)))
        if expected_total != total_size:
            raise ValueError(
                f"--input-shape 的元素数量({expected_total})与输入数据长度({total_size})不一致"
            )
        return override

    cleaned: List[Optional[int]] = []
    dynamic_indices: List[int] = []
    known_product = 1

    for idx, dim in enumerate(expected_shape):
        if isinstance(dim, int) and dim > 0:
            cleaned.append(int(dim))
            known_product *= int(dim)
        else:
            cleaned.append(None)
            dynamic_indices.append(idx)

    if not cleaned:
        return None

    if not dynamic_indices:
        if known_product != total_size:
            raise ValueError(
                f"ONNX 输入形状（{expected_shape}）总元素数 {known_product} 与输入数据长度 {total_size} 不匹配"
            )
        return tuple(cleaned)  # type: ignore[arg-type]

    if len(dynamic_indices) > 1:
        raise ValueError(
            "检测到多个动态维度，无法自动推断形状，请使用 --input-shape 显式指定"
        )

    dynamic_idx = dynamic_indices[0]
    if known_product == 0:
        raise ValueError("ONNX 输入形状存在为 0 的维度，无法推断实际形状")

    if total_size % known_product != 0:
        raise ValueError(
            f"输入数据长度({total_size})无法匹配 ONNX 形状 {expected_shape}，"
            "请确认输入或使用 --input-shape"
        )

    cleaned[dynamic_idx] = total_size // known_product
    return tuple(cleaned)  # type: ignore[arg-type]


def _load_plain_text_numbers(input_path: Path) -> np.ndarray:
    values: List[float] = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            values.extend(float(x) for x in stripped.split())
    if not values:
        raise ValueError(f"无法从文本文件 {input_path} 读取任何数字")
    return np.asarray(values, dtype=np.float32)


def _load_input_tensor(
        input_path: Path,
        expected_shape: List[Any],
        input_key: str,
        npz_key: Optional[str],
        override_shape: Optional[Tuple[int, ...]]
) -> np.ndarray:
    """
    从 JSON/NPY/NPZ/文本文件加载输入向量，并重塑为 ONNX 要求的形状
    """
    suffix = input_path.suffix.lower()

    if suffix == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if input_key in data:
                raw = data[input_key]
            elif len(data) == 1:
                raw = next(iter(data.values()))
            else:
                keys = ", ".join(data.keys())
                raise KeyError(f"{input_path} 中没有找到键 '{input_key}'，可用键: {keys}")
        else:
            raw = data
        array = np.asarray(raw, dtype=np.float32)
    elif suffix == ".npy":
        array = np.load(input_path).astype(np.float32)
    elif suffix == ".npz":
        npz_data = np.load(input_path)
        prefer_key = npz_key or input_key
        if prefer_key in npz_data:
            array = npz_data[prefer_key].astype(np.float32)
        elif len(npz_data.files) == 1:
            array = npz_data[npz_data.files[0]].astype(np.float32)
        else:
            keys = ", ".join(npz_data.files)
            raise KeyError(f"{input_path} 中找不到键 '{prefer_key}'，可选键: {keys}")
    else:
        array = _load_plain_text_numbers(input_path)

    flat_size = int(array.size)
    target_shape = _deduce_shape(flat_size, expected_shape, override_shape)
    if target_shape:
        try:
            array = array.reshape(target_shape)
        except ValueError as exc:
            raise ValueError(
                f"无法将输入 reshape 为 {target_shape}: {exc}"
            ) from exc
    return array.astype(np.float32, copy=False)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 ONNX Runtime 生成 inference witness 的命令行工具",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--onnx",
        required=True,
        help="ONNX 模型路径（例如 proof/model_client0_round0.onnx）",
    )
    parser.add_argument(
        "--input",
        help="输入张量文件（JSON/NPY/NPZ/纯文本）。若未指定且文件名符合约定，将自动搜索 input_client*_round*.json",
    )
    parser.add_argument(
        "--output",
        help="Witness 输出路径。若未指定，且 ONNX 文件名符合约定，将自动定向到 inference_client*_round*.json",
    )
    parser.add_argument(
        "--input-key",
        default="input_data",
        help="读取 JSON/NPZ 输入时使用的键名",
    )
    parser.add_argument(
        "--npz-key",
        help="当输入是 NPZ 文件时优先使用的键名（默认为 --input-key）",
    )
    parser.add_argument(
        "--input-shape",
        metavar="N",
        type=int,
        nargs="+",
        help="显式指定输入张量形状（如 1 3 32 32），用于多个动态维度或自动推断失败的场景",
    )
    parser.add_argument(
        "--quant-scale",
        type=int,
        default=_quant_scale_from_env(),
        help="量化缩放因子（默认读取 PROXYZK_QUANT_SCALE 或 1024）",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="日志等级（DEBUG/INFO/WARNING/ERROR）",
    )
    parser.add_argument(
        "--mode",
        default=_mode_from_env(),
        help="Witness 生成模式（default/proxyzk）。若未提供则读取 PROXYZK_WITNESS_MODE",
    )
    parser.add_argument(
        "--verify-stage-hash",
        dest="verify_stage_hash",
        help="可选：提供 stage_hash_records 目录以交叉验证 CLI 导出的 .stage_hash.json",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="仅审计 ONNX 算子集合（打印 op counts + unsupported 列表），不生成 witness",
    )
    parser.add_argument(
        "--audit-strict",
        action="store_true",
        help="与 --audit 搭配：若存在未支持算子则以非 0 退出码结束（CI/批量检查用）",
    )

    # StageSpec 相关：允许在生成 witness 时同步生成/控制 StageSpec（便于真实基准对比与复现实验环境）。
    parser.add_argument(
        "--emit-stage-spec",
        choices=["true", "false", "auto"],
        default=None,
        help="是否生成 StageSpec（覆盖 PROXYZK_EMIT_STAGE_SPEC；auto 表示不覆盖 env）",
    )
    parser.add_argument(
        "--stage-use-tiles",
        choices=["true", "false", "auto"],
        default=None,
        help="是否启用 per-tile stage（覆盖 PROXYZK_STAGE_USE_TILES；auto 表示不覆盖 env）",
    )
    parser.add_argument(
        "--stage-chunk",
        type=int,
        default=None,
        help="覆盖阶段切分（写入 PROXYZK_STAGE_CHUNK）",
    )
    parser.add_argument(
        "--stage-max-k",
        type=int,
        default=None,
        help="每阶段目标最大 K（写入 INFERENCE_STAGE_MAX_K/PROXYZK_STAGE_MAX_K，用于行数预算）",
    )
    return parser


def _configure_logging(level_name: str) -> logging.Logger:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger("onnx_witness_cli")


def _apply_stage_spec_cli_env(args: argparse.Namespace, logger: logging.Logger) -> None:
    def set_or_unset(key: str, mode: Optional[str]) -> None:
        if mode is None or mode == "auto":
            return
        os.environ[key] = "1" if mode == "true" else "0"

    set_or_unset("PROXYZK_EMIT_STAGE_SPEC", getattr(args, "emit_stage_spec", None))
    set_or_unset("PROXYZK_STAGE_USE_TILES", getattr(args, "stage_use_tiles", None))

    stage_chunk = getattr(args, "stage_chunk", None)
    if stage_chunk is not None and int(stage_chunk) > 0:
        os.environ["PROXYZK_STAGE_CHUNK"] = str(int(stage_chunk))

    stage_max_k = getattr(args, "stage_max_k", None)
    if stage_max_k is not None and int(stage_max_k) > 0:
        k = str(int(stage_max_k))
        os.environ["INFERENCE_STAGE_MAX_K"] = k
        os.environ["PROXYZK_STAGE_MAX_K"] = k

    if logger.level <= logging.DEBUG:
        logger.debug("[stage-spec] env overrides: %s", _stage_spec_env_snapshot())


def main(argv: Optional[List[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    logger = _configure_logging(args.log_level)
    _apply_stage_spec_cli_env(args, logger)

    onnx_path = _resolve_path(args.onnx)
    if onnx_path is None or not onnx_path.exists():
        raise FileNotFoundError(f"ONNX 模型不存在: {args.onnx}")

    # `--audit` 仅需要 ONNX 文件本身；不依赖 input/output 文件推断。
    if getattr(args, "audit", False):
        if not HAS_ONNX:
            raise RuntimeError("ONNX/ONNXRuntime 不可用，无法执行 --audit")
        logger.info("加载 ONNX 模型: %s", onnx_path)
        model = onnx.load(str(onnx_path))
        summary = _onnx_ops_summary(model)
        unknown, passthrough = _onnx_ops_diff(summary)
        report = {
            "onnx": str(onnx_path),
            "op_counts": summary["counts"],
            "unsupported_ops": unknown,
            "pass_through_ops": passthrough,
            "supported_ops_count": len(PROXYZK_SUPPORTED_ONNX_OPS),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if getattr(args, "audit_strict", False) and unknown:
            raise SystemExit(2)
        return

    inferred = _infer_neighbor_paths(onnx_path)
    input_path = _resolve_path(args.input) if args.input else inferred["input"]
    output_path = _resolve_path(args.output) if args.output else inferred["output"]

    if input_path is None or not input_path.exists():
        raise FileNotFoundError(
            f"未找到输入张量文件，请通过 --input 指定（目前搜索到: {input_path})"
        )

    if output_path is None:
        raise ValueError("无法推断输出路径，请使用 --output 显式指定")

    override_shape = _normalize_shape(args.input_shape)

    logger.info("加载 ONNX 模型: %s", onnx_path)
    mode = (args.mode or "default").strip().lower() or "default"
    generator = ONNXWitnessGenerator(str(onnx_path), logger=logger, mode=mode)
    session_inputs = generator.session.get_inputs()
    if not session_inputs:
        raise RuntimeError("ONNX 模型没有定义任何输入")
    if len(session_inputs) > 1:
        logger.warning("检测到 %d 个输入，仅使用第一个: %s", len(session_inputs), session_inputs[0].name)

    expected_shape = session_inputs[0].shape or []
    logger.debug("ONNX 输入形状描述: %s", expected_shape)

    tensor = _load_input_tensor(
        input_path=input_path,
        expected_shape=expected_shape,
        input_key=args.input_key,
        npz_key=args.npz_key,
        override_shape=override_shape,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    witness = generator.generate_witness(
        input_data=tensor,
        output_path=str(output_path),
        quant_scale=args.quant_scale,
    )

    logger.info(
        "✅ Witness 生成完成：%s (捕获 %d/%d 层)",
        output_path,
        len(witness.get("layers", [])),
        len(generator.graph.node),
    )

    if args.verify_stage_hash:
        stage_dir = Path(args.verify_stage_hash)
        if not stage_dir.exists():
            logger.warning("stage_hash 目录不存在：%s", stage_dir)
        else:
            try:
                verify_stage_hash_chain(stage_dir, logger=logger)
            except Exception as err:  # noqa: BLE001
                logger.error("stage_hash 链路校验失败: %s", err)
                raise


if __name__ == "__main__":
    main(sys.argv[1:])
