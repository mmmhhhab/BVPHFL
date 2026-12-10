#!/usr/bin/env python3
"""
Helper utilities for emitting StageSpec JSON files next to inference witnesses.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PATCH_TAG_RE = re.compile(
    r"patch(?P<idx>\d+)_r(?P<row>\d+)_c(?P<col>\d+)", re.IGNORECASE
)

_TRUE_SET = {"1", "true", "yes", "on", "auto"}
_FALSE_SET = {"0", "false", "no", "off"}
_TARGET_K_HINT = 0


def _load_layers_from_witness(witness_path: Path) -> List[Dict[str, Any]]:
    with witness_path.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    layers = payload.get("layers")
    if isinstance(layers, list) and layers:
        return layers
    layer_states = payload.get("layer_states")
    if isinstance(layer_states, list) and layer_states:
        return layer_states
    raise ValueError(f"witness 缺少 layers/layer_states: {witness_path}")


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUE_SET:
        return True
    if lowered in _FALSE_SET:
        return False
    return default


def _env_int(names: List[str]) -> int:
    for name in names:
        raw = os.getenv(name)
        if not raw:
            continue
        try:
            value = int(raw.strip())
        except ValueError:
            continue
        if value > 0:
            return value
    return 0


def _env_float(names: List[str], default: float) -> float:
    for name in names:
        raw = os.getenv(name)
        if not raw:
            continue
        try:
            return float(raw.strip())
        except ValueError:
            continue
    return default


_AUTO_TILE = True
_TILE_ROW_CHUNK = 0
_TILE_COL_CHUNK = 0
_TILE_MODE_ENABLED = False
_TILE_ENTRY_LIMIT = 512
_TILE_DISABLE_THRESHOLD = 100000000
_ROW_SCALE = 1.5
_ROW_OVERHEAD = 2048.0
_ROW_MINIMUM = 4096.0
_TILE_ONLY_OPS_RAW = "Conv,MaxPool,AveragePool"
_TILE_ONLY_OPS = {"Conv", "MaxPool", "AveragePool"}
_TILE_MIN_OUTPUTS = 1024


def _refresh_env_defaults() -> None:
    """在 CLI override 后刷新环境变量驱动的默认值。"""
    global _AUTO_TILE
    global _TILE_ROW_CHUNK
    global _TILE_COL_CHUNK
    global _TILE_MODE_ENABLED
    global _TILE_ENTRY_LIMIT
    global _TILE_DISABLE_THRESHOLD
    global _ROW_SCALE
    global _ROW_OVERHEAD
    global _ROW_MINIMUM
    global _TILE_ONLY_OPS_RAW
    global _TILE_ONLY_OPS
    global _TILE_MIN_OUTPUTS

    _AUTO_TILE = _env_bool("PROXYZK_STAGE_AUTO_TILE", True)
    _TILE_ROW_CHUNK = _env_int(
        [
            "PROXYZK_STAGE_TILE_ROW_CHUNK",
            "INFERENCE_STAGE_TILE_ROW_CHUNK",
        ]
    )
    _TILE_COL_CHUNK = _env_int(
        [
            "PROXYZK_STAGE_TILE_COL_CHUNK",
            "INFERENCE_STAGE_TILE_COL_CHUNK",
        ]
    )
    # P1：默认不使用 per-tile stage（避免自动生成 80~100+ stages，显著拖慢 proving/keygen）。
    # 需要按 tile 切分以压 K/内存时，请显式开启：PROXYZK_STAGE_USE_TILES=1
    _TILE_MODE_ENABLED = _env_bool("PROXYZK_STAGE_USE_TILES", False)
    _TILE_ENTRY_LIMIT = _env_int(["PROXYZK_STAGE_TILE_LIMIT", "INFERENCE_STAGE_TILE_LIMIT"])
    if _TILE_ENTRY_LIMIT <= 0:
        _TILE_ENTRY_LIMIT = 512
    _TILE_DISABLE_THRESHOLD = _env_int(
        ["PROXYZK_STAGE_TILE_DISABLE_THRESHOLD", "INFERENCE_STAGE_TILE_DISABLE_THRESHOLD"]
    )
    if _TILE_DISABLE_THRESHOLD <= 0:
        _TILE_DISABLE_THRESHOLD = 100000000
    _ROW_SCALE = max(
        _env_float(["INFERENCE_STAGE_ROW_SCALE", "PROXYZK_STAGE_ROW_SCALE"], 1.5),
        1.0,
    )
    _ROW_OVERHEAD = max(
        _env_float(["INFERENCE_STAGE_ROW_OVERHEAD", "PROXYZK_STAGE_ROW_OVERHEAD"], 2048.0),
        0.0,
    )
    _ROW_MINIMUM = max(
        _env_float(["INFERENCE_STAGE_ROW_MIN", "PROXYZK_STAGE_ROW_MIN"], 4096.0),
        0.0,
    )
    _TILE_ONLY_OPS_RAW = os.getenv("PROXYZK_STAGE_TILE_ONLY_OPS", "Conv,MaxPool,AveragePool")
    _TILE_ONLY_OPS = {tok.strip() for tok in _TILE_ONLY_OPS_RAW.split(",") if tok.strip()}
    _TILE_MIN_OUTPUTS = _env_int(["PROXYZK_STAGE_TILE_MIN_OUTPUTS", "INFERENCE_STAGE_TILE_MIN_OUTPUTS"])
    if _TILE_MIN_OUTPUTS <= 0:
        _TILE_MIN_OUTPUTS = 1024


_refresh_env_defaults()


def _target_output_from_k_env() -> int:
    global _TARGET_K_HINT
    env_keys = [
        "PROXYZK_STAGE_MAX_K",
        "INFERENCE_STAGE_MAX_K",
        "INFERENCE_TARGET_STAGE_K",
        "INFERENCE_TARGET_K",
    ]
    _TARGET_K_HINT = 0
    for key in env_keys:
        raw = os.getenv(key)
        if not raw:
            continue
        try:
            k_value = int(raw.strip())
        except ValueError:
            continue
        if k_value <= 0:
            continue
        capacity = float(2**k_value)
        if capacity <= _ROW_MINIMUM:
            continue
        allowed = capacity - _ROW_OVERHEAD
        if allowed <= 0:
            continue
        max_outputs = int(allowed / _ROW_SCALE)
        if max_outputs > 0:
            _TARGET_K_HINT = k_value
            return max_outputs
    _TARGET_K_HINT = 0
    return 0


def _layer_op_type(layer: Dict[str, Any]) -> str:
    for key in ("type", "layer_type", "op_type"):
        value = layer.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _layer_output_len(layer: Dict[str, Any]) -> int:
    try:
        return int(layer_output_length(layer))
    except Exception:
        return 0


def _layer_kernel_area(layer: Dict[str, Any], default: int = 1) -> int:
    attrs = layer.get("attrs") if isinstance(layer, dict) else None
    attrs = attrs if isinstance(attrs, dict) else {}
    kernel = attrs.get("kernel_shape") or attrs.get("kernel") or attrs.get("kernel_size")
    if isinstance(kernel, list) and kernel:
        try:
            kh = int(kernel[0]) if len(kernel) > 0 else 1
            kw = int(kernel[1]) if len(kernel) > 1 else kh
            kh = max(1, kh)
            kw = max(1, kw)
            return kh * kw
        except Exception:
            return default
    return default


def _layer_in_channels(layer: Dict[str, Any]) -> int:
    shape = layer.get("input_shape")
    if isinstance(shape, list) and len(shape) >= 2 and isinstance(shape[1], int):
        return max(1, int(shape[1]))
    return 1


def _layer_groups(layer: Dict[str, Any]) -> int:
    attrs = layer.get("attrs") if isinstance(layer, dict) else None
    attrs = attrs if isinstance(attrs, dict) else {}
    groups = attrs.get("group") or attrs.get("groups")
    try:
        g = int(groups)
        return max(1, g)
    except Exception:
        return 1


def _layer_estimated_rows(layer: Dict[str, Any]) -> int:
    op = _layer_op_type(layer)
    out_len = _layer_output_len(layer)
    if out_len <= 0:
        return 0
    if op in {"Relu", "Clip", "Sigmoid", "Tanh", "Gelu", "LeakyRelu", "Activation"}:
        return out_len
    if op in {"Add", "Sub", "Mul", "Div"}:
        return out_len
    if op in {"Flatten", "Reshape", "Concat", "Split", "Pad", "Padding", "Constant"}:
        return out_len
    if op in {"MaxPool", "AveragePool"}:
        return out_len * _layer_kernel_area(layer, default=1)
    if op in {"Gemm", "Linear"}:
        in_dim = 1
        shape = layer.get("input_shape")
        if isinstance(shape, list) and shape:
            last = shape[-1]
            if isinstance(last, int) and last > 0:
                in_dim = int(last)
        return out_len * max(1, in_dim)
    if op in {"Conv", "ConvInteger"}:
        kernel_area = _layer_kernel_area(layer, default=1)
        in_ch = _layer_in_channels(layer)
        groups = _layer_groups(layer)
        mults = max(1, (in_ch // max(1, groups))) * kernel_area
        # 经验估计：严格语义下每个 output 需要 ~3*mults + 常数 行。
        rows_per_out = 3 * mults + 1
        return out_len * rows_per_out
    return out_len


def _partition_tile_range(range_value: Optional[List[int]], chunk_size: int) -> List[Optional[List[int]]]:
    if not range_value or len(range_value) < 2 or chunk_size <= 0:
        return [None]
    try:
        start = int(range_value[0])
        end = int(range_value[1])
    except (TypeError, ValueError):
        return [None]
    span = max(0, end - start)
    if span == 0:
        return [None]
    if chunk_size >= span:
        return [[0, span]]
    slices: List[List[int]] = []
    cursor = 0
    while cursor < span:
        nxt = min(span, cursor + chunk_size)
        slices.append([cursor, nxt])
        if nxt >= span:
            break
        cursor = nxt
    return slices or [None]


def _layer_forces_boundary(layer: Dict[str, Any]) -> bool:
    attrs = layer.get("attrs") or {}
    if attrs.get("force_stage_boundary"):
        return True
    if attrs.get("chunk_virtual_layer"):
        return True
    chunk_info = attrs.get("chunk_info")
    if isinstance(chunk_info, dict) and chunk_info.get("is_last"):
        return True
    name = str(layer.get("name") or "")
    if "chunk" in name.lower() and isinstance(chunk_info, dict):
        return True
    return False


def _extract_patch_meta(path: Path) -> Dict[str, Optional[int]]:
    match = _PATCH_TAG_RE.search(path.stem)
    if not match:
        return {}
    try:
        patch_index = int(match.group("idx"))
        patch_row = int(match.group("row"))
        patch_col = int(match.group("col"))
    except (ValueError, TypeError):
        return {}
    return {
        "patch_index": patch_index,
        "patch_row": patch_row,
        "patch_col": patch_col,
    }


def _determine_chunk_len(total_layers: int) -> int:
    if total_layers <= 0:
        return 0
    direct = _env_int(
        ["PROXYZK_STAGE_CHUNK", "INFERENCE_STAGE_CHUNK", "PROXYZK_STAGE_LAYER_CHUNK"]
    )
    if direct > 0:
        return min(total_layers, direct)
    stage_target = _env_int(["PROXYZK_STAGE_COUNT", "INFERENCE_STAGE_COUNT"])
    if stage_target > 1:
        return max(1, math.ceil(total_layers / stage_target))
    auto_target = _env_int(
        [
            "PROXYZK_STAGE_AUTO_CHUNK_TARGET",
            "INFERENCE_STAGE_AUTO_CHUNK_TARGET",
            "INFERENCE_STAGE_CHUNK_HINT",
        ]
    )
    if auto_target > 0:
        return min(total_layers, auto_target)
    conv_hint = _env_int(["PROXYZK_AUTO_CONV_CHUNK_TARGET"])
    if conv_hint > 0:
        return min(total_layers, conv_hint)
    default_cap = _env_int(["PROXYZK_STAGE_DEFAULT_CHUNK"])
    if default_cap <= 0:
        default_cap = 6
    return min(total_layers, default_cap)


def _determine_output_target() -> int:
    k_based = _target_output_from_k_env()
    if k_based > 0:
        return k_based
    raw = os.getenv("PROXYZK_STAGE_MAX_OUTPUT")
    if raw is not None:
        try:
            value = int(raw.strip())
            if value > 0:
                return value
        except ValueError:
            pass
    raw = os.getenv("PROXYZK_STAGE_AUTO_TARGET_OUTPUTS")
    if raw is not None:
        try:
            value = int(raw.strip())
            return value if value > 0 else 0
        except ValueError:
            return 0
    raw = os.getenv("PROXYZK_STAGE_CHUNK_OUTPUTS")
    if raw is not None:
        try:
            value = int(raw.strip())
            return value if value > 0 else 0
        except ValueError:
            return 0
    # 默认 20k，可通过 env 覆盖；设置 env=0 表示禁用
    return 20000


def should_emit_stage_spec() -> bool:
    emit_flag = _env_bool("PROXYZK_EMIT_STAGE_SPEC", True)
    if emit_flag:
        return True
    proof_system = (os.getenv("PROOF_SYSTEM") or "").lower()
    if "nova" in proof_system:
        return True
    auto_flag = _env_bool("INFERENCE_STAGE_AUTO_CHUNK", False)
    return auto_flag


def default_stage_spec_path(witness_path: Path) -> Path:
    return witness_path.with_name(f"{witness_path.stem}_stage_spec.json")


def relative_stage_spec_path(stage_path: Path, witness_path: Path) -> str:
    witness_dir = witness_path.parent
    try:
        rel = stage_path.relative_to(witness_dir)
        return rel.as_posix()
    except ValueError:
        return stage_path.as_posix()


def build_stage_spec_payload(
    witness_path: Path, layers: List[Dict[str, Any]], *, kind: str = "inference"
) -> Optional[Dict[str, Any]]:
    # 允许调用方在运行时通过 os.environ 覆盖 StageSpec 参数（避免 import-time 缓存导致不生效）。
    _refresh_env_defaults()
    total_layers = len(layers)
    if total_layers == 0:
        return None
    chunk_len = _determine_chunk_len(total_layers)
    output_target = _determine_output_target()
    row_budget = _target_budget_rows()
    patch_meta = _extract_patch_meta(witness_path)
    chunks: List[Dict[str, Any]] = []
    stage_index = 0
    start = 0
    outputs_since_boundary = 0
    rows_since_boundary = 0
    tile_mode_used = False

    def flush(end_idx: int) -> None:
        nonlocal stage_index, start, outputs_since_boundary, rows_since_boundary
        end = min(total_layers, end_idx)
        if end <= start:
            return
        chunk_entry: Dict[str, Any] = {
            "stage_index": stage_index,
            "layer_start": start,
            "layer_end": end,
            "witness_name": witness_path.name,
        }
        if patch_meta:
            chunk_entry.update(patch_meta)
        chunks.append(chunk_entry)
        stage_index += 1
        start = end
        outputs_since_boundary = 0
        rows_since_boundary = 0

    def _attach_tile_entries(layer_idx: int, layer_obj: Dict[str, Any]) -> int:
        # NOTE: this function is kept for backward compatibility with older patches;
        # current implementation uses `_collect_tile_entries` below to ensure that
        # non-tile chunks are flushed *before* tile chunks so stage order remains
        # consistent (required for stage hash chaining).
        nonlocal stage_index, tile_mode_used
        if not _TILE_MODE_ENABLED:
            return 0
        op = _layer_op_type(layer_obj)
        output_len = _layer_output_len(layer_obj)
        # 降噪：默认仅对重算子做 tile（避免 stage 爆炸），除非 layer 自带 tile_plan/tile_outputs。
        tile_outputs = layer_obj.get("tile_outputs") if layer_obj else None
        raw_attrs = layer_obj.get("attrs")
        attrs = raw_attrs if isinstance(raw_attrs, dict) else {}
        tile_plan = attrs.get("tile_plan")
        has_explicit_tile = bool(tile_plan) or (isinstance(tile_outputs, list) and tile_outputs)
        if not has_explicit_tile:
            if _TILE_ONLY_OPS and op and op not in _TILE_ONLY_OPS:
                return 0
            if output_len < _TILE_MIN_OUTPUTS:
                return 0
            if row_budget is not None and row_budget > 0 and _layer_estimated_rows(layer_obj) <= row_budget:
                return 0

        shape = layer_obj.get("output_shape") if isinstance(layer_obj, dict) else []
        synthesized_tiles: List[Dict[str, Any]] = []
        if (not isinstance(tile_outputs, list) or not tile_outputs) and tile_plan:
            synthesized_tiles = _synthesize_plan_tiles(tile_plan)
        # 可选：若启用强制合成且缺少 tile_outputs/tile_plan，则根据输出形状按行/列 chunk 合成虚拟 tile
        if (
            (not isinstance(tile_outputs, list) or not tile_outputs)
            and not synthesized_tiles
            and _env_bool("PROXYZK_STAGE_FORCE_SYNTH_TILE", True)
        ):
            if isinstance(shape, list) and len(shape) >= 2:
                height = shape[-2]
                width = shape[-1]
                if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
                    row_ranges = _partition_tile_range([0, height], _TILE_ROW_CHUNK or height)
                    col_ranges = _partition_tile_range([0, width], _TILE_COL_CHUNK or width)
                    for r_idx, rr in enumerate(row_ranges):
                        for c_idx, cr in enumerate(col_ranges):
                            synthesized_tiles.append(
                                {
                                    "tile_index": len(synthesized_tiles),
                                    "grid_row": r_idx,
                                    "grid_col": c_idx,
                                    "row_range": rr or [0, height],
                                    "col_range": cr or [0, width],
                                }
                            )
        if not isinstance(tile_outputs, list) or not tile_outputs:
            if not synthesized_tiles:
                return 0
            tile_outputs = synthesized_tiles
        if output_len >= _TILE_DISABLE_THRESHOLD:
            return 0
        if _TILE_ENTRY_LIMIT > 0 and len(tile_outputs) > _TILE_ENTRY_LIMIT:
            return 0
        layer_name = layer_obj.get("name") or f"layer{layer_idx:03d}"
        plan_row_ranges = (
            tile_plan.get("row_ranges") if isinstance(tile_plan, dict) else None
        )
        plan_col_ranges = (
            tile_plan.get("col_ranges") if isinstance(tile_plan, dict) else None
        )
        # 若未指定行/列 chunk，且开启自动 tile，则按输出尺寸自适应
        row_chunk = _TILE_ROW_CHUNK
        col_chunk = _TILE_COL_CHUNK
        # 自动估算 chunk：根据输出尺寸、通道数和预算行数
        if _AUTO_TILE and (row_chunk <= 0 or col_chunk <= 0):
            budget = _target_budget_rows()
            channels = 1
            if isinstance(shape, list) and len(shape) >= 3 and isinstance(shape[-3], int):
                channels = max(1, shape[-3])
            row_chunk, col_chunk = _auto_tile_chunks(
                height=shape[-2] if isinstance(shape, list) and len(shape) >= 2 else 0,
                width=shape[-1] if isinstance(shape, list) and len(shape) >= 2 else 0,
                channels=channels,
                tile_limit=_TILE_ENTRY_LIMIT if _TILE_ENTRY_LIMIT > 0 else 512,
                budget_rows=budget,
            )
        if row_chunk <= 0:
            row_chunk = _TILE_ROW_CHUNK if _TILE_ROW_CHUNK > 0 else 1
        if col_chunk <= 0:
            col_chunk = _TILE_COL_CHUNK if _TILE_COL_CHUNK > 0 else 1

        for tile_entry in tile_outputs:
            meta_keys = (
                "tile_index",
                "tile_id",
                "grid_row",
                "grid_col",
                "row_range",
                "col_range",
                "tile_shape",
                "slice",
            )
            tile_meta = {
                key: tile_entry.get(key)
                for key in meta_keys
                if key in tile_entry
            }
            grid_row = tile_entry.get("grid_row")
            grid_col = tile_entry.get("grid_col")
            if (
                tile_meta.get("row_range") is None
                and isinstance(plan_row_ranges, list)
                and isinstance(grid_row, int)
                and 0 <= grid_row < len(plan_row_ranges)
            ):
                tile_meta["row_range"] = plan_row_ranges[grid_row]
            if (
                tile_meta.get("col_range") is None
                and isinstance(plan_col_ranges, list)
                and isinstance(grid_col, int)
                and 0 <= grid_col < len(plan_col_ranges)
            ):
                tile_meta["col_range"] = plan_col_ranges[grid_col]
            # 默认不再对子 tile_outputs 进行二次切分，避免与 witness 中的切片定义不一致
            disable_subslice = synthesized_tiles or _env_bool("PROXYZK_STAGE_DISABLE_TILE_SUBSLICE", True)
            if disable_subslice:
                row_partials = [None]
                col_partials = [None]
            else:
                row_partials = _partition_tile_range(tile_meta.get("row_range"), row_chunk)
                col_partials = _partition_tile_range(tile_meta.get("col_range"), col_chunk)

            for row_slice in row_partials:
                for col_slice in col_partials:
                    new_meta = dict(tile_meta)
                    if row_slice is not None and tile_meta.get("row_range"):
                        base = tile_meta["row_range"]
                        new_meta["row_slice"] = row_slice
                        new_meta["row_range"] = [
                            int(base[0]) + row_slice[0],
                            int(base[0]) + row_slice[1],
                        ]
                    if col_slice is not None and tile_meta.get("col_range"):
                        base = tile_meta["col_range"]
                        new_meta["col_slice"] = col_slice
                        new_meta["col_range"] = [
                            int(base[0]) + col_slice[0],
                            int(base[0]) + col_slice[1],
                        ]
                    chunk_entry: Dict[str, Any] = {
                        "stage_index": stage_index,
                        "layer_start": layer_idx,
                        "layer_end": min(layer_idx + 1, total_layers),
                        "witness_name": witness_path.name,
                        "layer_name": layer_name,
                        "tile": new_meta,
                    }
                    if patch_meta:
                        chunk_entry.update(patch_meta)
                    if tile_plan:
                        chunk_entry["tile_plan"] = tile_plan
                    chunks.append(chunk_entry)
                    stage_index += 1
        tile_mode_used = True
        return len(tile_outputs)

    def _collect_tile_entries(layer_idx: int, layer_obj: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], str]:
        """
        Return (tile_entries, tile_plan, layer_name) without assigning stage_index.
        This allows the caller to flush accumulated non-tile chunks *before* appending
        tile chunks, preserving the topological order of stages.
        """
        if not _TILE_MODE_ENABLED or not isinstance(layer_obj, dict):
            return [], None, ""

        op = _layer_op_type(layer_obj)
        output_len = _layer_output_len(layer_obj)
        tile_outputs = layer_obj.get("tile_outputs") if layer_obj else None
        raw_attrs = layer_obj.get("attrs")
        attrs = raw_attrs if isinstance(raw_attrs, dict) else {}
        tile_plan = attrs.get("tile_plan") if isinstance(attrs, dict) else None
        has_explicit_tile = bool(tile_plan) or (isinstance(tile_outputs, list) and tile_outputs)

        if not has_explicit_tile:
            if _TILE_ONLY_OPS and op and op not in _TILE_ONLY_OPS:
                return [], tile_plan, ""
            if output_len < _TILE_MIN_OUTPUTS:
                return [], tile_plan, ""
            if row_budget is not None and row_budget > 0 and _layer_estimated_rows(layer_obj) <= row_budget:
                return [], tile_plan, ""

        synthesized_tiles: List[Dict[str, Any]] = []
        shape = layer_obj.get("output_shape") if isinstance(layer_obj, dict) else []
        if (not isinstance(tile_outputs, list) or not tile_outputs) and tile_plan:
            synthesized_tiles = _synthesize_plan_tiles(tile_plan)
        if (
            (not isinstance(tile_outputs, list) or not tile_outputs)
            and not synthesized_tiles
            and _env_bool("PROXYZK_STAGE_FORCE_SYNTH_TILE", True)
        ):
            if isinstance(shape, list) and len(shape) >= 2:
                height = shape[-2]
                width = shape[-1]
                if isinstance(height, int) and isinstance(width, int) and height > 0 and width > 0:
                    row_ranges = _partition_tile_range([0, height], _TILE_ROW_CHUNK or height)
                    col_ranges = _partition_tile_range([0, width], _TILE_COL_CHUNK or width)
                    for r_idx, rr in enumerate(row_ranges):
                        for c_idx, cr in enumerate(col_ranges):
                            synthesized_tiles.append(
                                {
                                    "tile_index": len(synthesized_tiles),
                                    "grid_row": r_idx,
                                    "grid_col": c_idx,
                                    "row_range": rr or [0, height],
                                    "col_range": cr or [0, width],
                                }
                            )
        if not isinstance(tile_outputs, list) or not tile_outputs:
            if not synthesized_tiles:
                return [], tile_plan, ""
            tile_outputs = synthesized_tiles

        if output_len >= _TILE_DISABLE_THRESHOLD:
            return [], tile_plan, ""
        if _TILE_ENTRY_LIMIT > 0 and len(tile_outputs) > _TILE_ENTRY_LIMIT:
            return [], tile_plan, ""

        layer_name = layer_obj.get("name") or f"layer{layer_idx:03d}"
        plan_row_ranges = tile_plan.get("row_ranges") if isinstance(tile_plan, dict) else None
        plan_col_ranges = tile_plan.get("col_ranges") if isinstance(tile_plan, dict) else None

        row_chunk = _TILE_ROW_CHUNK
        col_chunk = _TILE_COL_CHUNK
        if _AUTO_TILE and (row_chunk <= 0 or col_chunk <= 0):
            budget = _target_budget_rows()
            channels = 1
            if isinstance(shape, list) and len(shape) >= 3 and isinstance(shape[-3], int):
                channels = max(1, shape[-3])
            row_chunk, col_chunk = _auto_tile_chunks(
                height=shape[-2] if isinstance(shape, list) and len(shape) >= 2 else 0,
                width=shape[-1] if isinstance(shape, list) and len(shape) >= 2 else 0,
                channels=channels,
                tile_limit=_TILE_ENTRY_LIMIT if _TILE_ENTRY_LIMIT > 0 else 512,
                budget_rows=budget,
            )
        if row_chunk <= 0:
            row_chunk = _TILE_ROW_CHUNK if _TILE_ROW_CHUNK > 0 else 1
        if col_chunk <= 0:
            col_chunk = _TILE_COL_CHUNK if _TILE_COL_CHUNK > 0 else 1

        entries: List[Dict[str, Any]] = []
        for tile_entry in tile_outputs:
            if not isinstance(tile_entry, dict):
                continue
            meta_keys = (
                "tile_index",
                "tile_id",
                "grid_row",
                "grid_col",
                "row_range",
                "col_range",
                "tile_shape",
                "slice",
            )
            tile_meta = {key: tile_entry.get(key) for key in meta_keys if key in tile_entry}
            grid_row = tile_entry.get("grid_row")
            grid_col = tile_entry.get("grid_col")
            if (
                tile_meta.get("row_range") is None
                and isinstance(plan_row_ranges, list)
                and isinstance(grid_row, int)
                and 0 <= grid_row < len(plan_row_ranges)
            ):
                tile_meta["row_range"] = plan_row_ranges[grid_row]
            if (
                tile_meta.get("col_range") is None
                and isinstance(plan_col_ranges, list)
                and isinstance(grid_col, int)
                and 0 <= grid_col < len(plan_col_ranges)
            ):
                tile_meta["col_range"] = plan_col_ranges[grid_col]

            disable_subslice = synthesized_tiles or _env_bool("PROXYZK_STAGE_DISABLE_TILE_SUBSLICE", True)
            if disable_subslice:
                row_partials = [None]
                col_partials = [None]
            else:
                row_partials = _partition_tile_range(tile_meta.get("row_range"), row_chunk)
                col_partials = _partition_tile_range(tile_meta.get("col_range"), col_chunk)

            for row_slice in row_partials:
                for col_slice in col_partials:
                    new_meta = dict(tile_meta)
                    if row_slice is not None and tile_meta.get("row_range"):
                        base = tile_meta["row_range"]
                        new_meta["row_slice"] = row_slice
                        new_meta["row_range"] = [int(base[0]) + row_slice[0], int(base[0]) + row_slice[1]]
                    if col_slice is not None and tile_meta.get("col_range"):
                        base = tile_meta["col_range"]
                        new_meta["col_slice"] = col_slice
                        new_meta["col_range"] = [int(base[0]) + col_slice[0], int(base[0]) + col_slice[1]]
                    entries.append(new_meta)

        return entries, tile_plan if isinstance(tile_plan, dict) else None, layer_name

    for idx, layer in enumerate(layers):
        tile_entries: List[Dict[str, Any]] = []
        tile_plan: Optional[Dict[str, Any]] = None
        layer_name: str = ""
        if isinstance(layer, dict):
            tile_entries, tile_plan, layer_name = _collect_tile_entries(idx, layer)
        if tile_entries:
            # IMPORTANT: flush non-tile chunk BEFORE tile chunks, otherwise the stage order
            # can become non-monotonic (e.g. appending 1..3 after 3..4), breaking stage chaining.
            flush(idx)
            for new_meta in tile_entries:
                chunk_entry: Dict[str, Any] = {
                    "stage_index": stage_index,
                    "layer_start": idx,
                    "layer_end": min(idx + 1, total_layers),
                    "witness_name": witness_path.name,
                    "layer_name": layer_name or (layer.get("name") if isinstance(layer, dict) else f"layer{idx:03d}"),
                    "tile": new_meta,
                }
                if patch_meta:
                    chunk_entry.update(patch_meta)
                if tile_plan:
                    chunk_entry["tile_plan"] = tile_plan
                chunks.append(chunk_entry)
                stage_index += 1
            tile_mode_used = True
            start = idx + 1
            outputs_since_boundary = 0
            rows_since_boundary = 0
            continue
        boundary = False
        layer_outputs = layer_output_length(layer)
        layer_rows = _layer_estimated_rows(layer) if isinstance(layer, dict) else 0
        outputs_since_boundary += layer_outputs
        rows_since_boundary += layer_rows
        if chunk_len > 0 and (idx + 1 - start) >= chunk_len:
            boundary = True
        if _layer_forces_boundary(layer):
            boundary = True
        if not boundary and output_target > 0 and outputs_since_boundary >= output_target:
            boundary = True
        if not boundary and row_budget is not None and row_budget > 0 and rows_since_boundary >= row_budget:
            boundary = True
        if boundary:
            flush(idx + 1)

    flush(total_layers)

    # 对 training witness 做保守修正：
    # 若自动规划后只得到 1 个 chunk，但层数 > 1，则默认拆成 2 段。
    # 这是为了避免某些小型全连接模型（如 HeartMLP）落入单-stage 直证分支后，
    # 出现“prove 成功但 verify 失败”的不稳定路径。
    if (
        kind == "training"
        and total_layers > 1
        and len(chunks) == 1
        and not _env_bool("PROXYZK_ALLOW_SINGLE_TRAINING_STAGE", False)
    ):
        split = max(1, min(total_layers - 1, math.ceil(total_layers / 2)))
        chunks = [
            {
                "stage_index": 0,
                "layer_start": 0,
                "layer_end": split,
                "witness_name": witness_path.name,
            },
            {
                "stage_index": 1,
                "layer_start": split,
                "layer_end": total_layers,
                "witness_name": witness_path.name,
            },
        ]
        if patch_meta:
            for chunk in chunks:
                chunk.update(patch_meta)

    if not chunks:
        return None

    if len(chunks) < 1 and not _env_bool("PROXYZK_FORCE_STAGE_SPEC", False):
        return None

    version = 2 if tile_mode_used else 1
    payload: Dict[str, Any] = {
        "version": version,
        "total_layers": total_layers,
        "kind": kind,
        "chunks": chunks,
    }
    stage_meta: Dict[str, Any] = {}
    if output_target > 0:
        stage_meta["output_target"] = output_target
    if row_budget is not None and row_budget > 0:
        stage_meta["row_budget_rows"] = row_budget
        stage_meta["row_estimator"] = "v1"
        stage_meta["tile_only_ops"] = sorted(_TILE_ONLY_OPS)
    if _TARGET_K_HINT > 0:
        stage_meta["k_hint"] = _TARGET_K_HINT
    stage_meta["row_scale"] = _ROW_SCALE
    stage_meta["row_overhead"] = _ROW_OVERHEAD
    stage_meta["row_min"] = _ROW_MINIMUM
    if tile_mode_used:
        stage_meta["tile_mode"] = True
        if _TILE_ROW_CHUNK > 0:
            stage_meta["tile_row_chunk"] = _TILE_ROW_CHUNK
        if _TILE_COL_CHUNK > 0:
            stage_meta["tile_col_chunk"] = _TILE_COL_CHUNK
    if kind == "training" and len(chunks) == 2 and total_layers > 1:
        stage_meta["forced_min_training_stages"] = len(chunks)
    if stage_meta:
        payload["stage_meta"] = stage_meta
    return payload


def _synthesize_plan_tiles(tile_plan: Dict[str, Any]) -> List[Dict[str, Any]]:
    row_ranges = tile_plan.get("row_ranges") or []
    col_ranges = tile_plan.get("col_ranges") or []
    total_tiles = tile_plan.get("total_tiles")
    synthesized: List[Dict[str, Any]] = []
    idx = 0
    for row_idx, row_range in enumerate(row_ranges):
        for col_idx, col_range in enumerate(col_ranges):
            tile_meta: Dict[str, Any] = {
                "tile_index": idx,
                "tile_id": f"tile_r{row_idx:02d}_c{col_idx:02d}",
                "grid_row": row_idx,
                "grid_col": col_idx,
                "row_range": row_range,
                "col_range": col_range,
            }
            synthesized.append(tile_meta)
            idx += 1
    if total_tiles and total_tiles > len(synthesized):
        for extra_idx in range(len(synthesized), total_tiles):
            tile_meta = {
                "tile_index": extra_idx,
                "tile_id": f"tile_{extra_idx:03d}",
            }
            synthesized.append(tile_meta)
    return synthesized


def _normalize_hex(value: str) -> str:
    trimmed = value.strip()
    if trimmed.startswith("0x") or trimmed.startswith("0X"):
        return trimmed.lower()
    return f"0x{trimmed.lower()}"


def _extract_stage_from_filename(path: Path) -> Optional[int]:
    name = path.stem
    match = re.search(r"stage(?P<idx>\d+)", name, re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group("idx"))
    except (TypeError, ValueError):
        return None


def _chain_hex_from_entry(entry: Any) -> Optional[str]:
    if entry is None:
        return None
    if isinstance(entry, str):
        return _normalize_hex(entry)
    if isinstance(entry, dict):
        elements = entry.get("elements")
        if isinstance(elements, list) and elements:
            first = elements[0]
            if isinstance(first, str):
                return _normalize_hex(first)
        hex_value = entry.get("hex")
        if isinstance(hex_value, str):
            return _normalize_hex(hex_value)
    if isinstance(entry, list) and entry:
        first = entry[0]
        if isinstance(first, str):
            return _normalize_hex(first)
    return None


def verify_stage_hash_chain(stage_hash_dir: Path | str, logger: Optional[Any] = None) -> None:
    """读取 stage_hash_records/*.json 并验证 H_out == H_in。"""

    stage_dir = Path(stage_hash_dir)
    if not stage_dir.exists():
        raise FileNotFoundError(f"stage hash 目录不存在: {stage_dir}")
    stage_files = sorted(stage_dir.glob("stage*_hash.json"))
    if not stage_files:
        raise FileNotFoundError(f"在 {stage_dir} 下找不到 stage*_hash.json")
    records: List[Dict[str, Any]] = []
    for path in stage_files:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        stage_index = payload.get("stage_index")
        if stage_index is None:
            stage_index = _extract_stage_from_filename(path)
        if stage_index is None:
            raise ValueError(f"文件 {path} 缺少 stage_index 字段")
        chain = payload.get("hash_chain") or {}
        chain_in = _chain_hex_from_entry(chain.get("chain_in"))
        chain_out = _chain_hex_from_entry(chain.get("chain_out"))
        input_hex = chain_in or (
            payload.get("input_hash") and _normalize_hex(payload["input_hash"])
        )
        output_hex = chain_out or (
            payload.get("output_hash") and _normalize_hex(payload["output_hash"])
        )
        records.append(
            {
                "stage_index": stage_index,
                "input_hex": input_hex,
                "output_hex": output_hex,
                "path": path,
            }
        )
    records.sort(key=lambda item: item["stage_index"])
    for current, nxt in zip(records, records[1:]):
        prev_out = current["output_hex"]
        next_in = nxt["input_hex"]
        if prev_out and next_in and prev_out != next_in:
            raise ValueError(
                f"阶段 {current['stage_index']} 的 output_hash ({current['path']}) 与阶段 {nxt['stage_index']} 的 input_hash ({nxt['path']}) 不一致"
            )
    message = f"已校验 {len(records)} 个 stage_hash.json，链路一致"
    if logger is not None:
        logger.info(message)
    else:
        print(message)


def emit_stage_spec_for_witness(
    witness_path: Path,
    layers: List[Dict[str, Any]],
    *,
    logger=None,
    kind: str = "inference",
) -> Optional[Path]:
    if not should_emit_stage_spec():
        return None
    payload = build_stage_spec_payload(witness_path, layers, kind=kind)
    if not payload:
        return None
    stage_path = default_stage_spec_path(witness_path)
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    try:
        current = stage_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        current = None
    if current != serialized:
        stage_path.write_text(serialized, encoding="utf-8")
        if logger:
            logger.info(
                "[stage-spec] ✅ 写入 %s (总层=%d, 阶段数=%d)",
                stage_path,
                payload["total_layers"],
                len(payload["chunks"]),
            )
    else:
        if logger:
            logger.debug(
                "[stage-spec] 已存在最新 StageSpec: %s (阶段数=%d)",
                stage_path,
                len(payload["chunks"]),
            )
    return stage_path


def layer_output_length(layer: Dict[str, Any]) -> int:
    output = layer.get("output")
    if isinstance(output, list) and output:
        return len(output)
    shape = layer.get("output_shape") or []
    if isinstance(shape, list) and shape:
        total = 1
        for dim in shape:
            if not isinstance(dim, int) or dim <= 0:
                return 0
            total *= dim
        return total
    return 0


def _target_budget_rows() -> Optional[int]:
    """根据 k 环境变量推导每阶段可用行数预算。"""
    k_env = _env_int(["INFERENCE_STAGE_MAX_K", "PROXYZK_STAGE_MAX_K", "INFERENCE_TARGET_K", "INFERENCE_TARGET_STAGE_K"])
    if k_env > 0:
        return max(0, (1 << k_env) - int(_ROW_OVERHEAD))
    return None


def _estimate_rows_for_tile(height: int, width: int, channels: int) -> int:
    """粗估一个 tile 需要的行数（非常保守）。"""
    if height <= 0 or width <= 0 or channels <= 0:
        return 0
    output_len = height * width * channels
    return int(math.ceil(output_len * _ROW_SCALE + _ROW_OVERHEAD))


def _auto_tile_chunks(height: int, width: int, channels: int, tile_limit: int, budget_rows: Optional[int]) -> Tuple[int, int]:
    """
    根据预算自动决定行/列 chunk。
    - 优先让单 tile 行数 <= budget_rows；
    - 不超过 tile_limit 个 tile（若 tile_limit>0）。
    """
    if height <= 0 or width <= 0:
        return height or 1, width or 1
    tiles_h = 1
    tiles_w = 1
    if budget_rows is None or budget_rows <= 0:
        # 无预算时仅按 tile_limit 粗分
        target_tiles = max(1, tile_limit // 2) if tile_limit > 0 else 1
        side = math.sqrt(target_tiles)
        tiles_h = max(1, int(math.ceil(side)))
        tiles_w = max(1, int(math.ceil(side)))
    else:
        # 迭代细分直到每 tile 满足预算或达到 tile_limit
        def tile_rows(th, tw):
            h = int(math.ceil(height / th))
            w = int(math.ceil(width / tw))
            return _estimate_rows_for_tile(h, w, channels)
        max_tiles = tile_limit if tile_limit > 0 else 4096
        while tile_rows(tiles_h, tiles_w) > budget_rows and tiles_h * tiles_w < max_tiles:
            # 按更长边优先细分
            if height / tiles_h >= width / tiles_w:
                tiles_h += 1
            else:
                tiles_w += 1
        # 防止超过上限
        tiles_h = max(1, min(tiles_h, height))
        tiles_w = max(1, min(tiles_w, width))
    row_chunk = max(1, int(math.ceil(height / tiles_h)))
    col_chunk = max(1, int(math.ceil(width / tiles_w)))
    return row_chunk, col_chunk


def _apply_cli_overrides(args: argparse.Namespace) -> None:
    if getattr(args, "stage_chunk", None):
        os.environ["PROXYZK_STAGE_CHUNK"] = str(args.stage_chunk)
    stage_tiles = getattr(args, "stage_use_tiles", None)
    if stage_tiles is not None:
        if stage_tiles == "auto":
            os.environ.pop("PROXYZK_STAGE_USE_TILES", None)
        else:
            os.environ["PROXYZK_STAGE_USE_TILES"] = "1" if stage_tiles == "true" else "0"
    _refresh_env_defaults()


def _command_emit(args: argparse.Namespace) -> int:
    witness_path = Path(args.witness).expanduser()
    if not witness_path.exists():
        raise FileNotFoundError(f"witness 文件不存在: {witness_path}")
    if args.onnx:
        onnx_path = Path(args.onnx).expanduser()
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")
    try:
        layers = _load_layers_from_witness(witness_path)
    except ValueError as exc:
        print(f"[stage-spec] 读取 witness 失败: {exc}")
        return 1
    _apply_cli_overrides(args)
    payload = build_stage_spec_payload(witness_path, layers, kind=args.kind)
    if not payload:
        print("[stage-spec] witness 不包含层信息，无法生成 StageSpec")
        return 1
    out_path = Path(args.output).expanduser() if args.output else default_stage_spec_path(witness_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[stage-spec] ✅ 写入 {out_path} (总层={payload['total_layers']}, 阶段数={len(payload['chunks'])})"
    )
    return 0


def _command_verify(args: argparse.Namespace) -> int:
    verify_stage_hash_chain(Path(args.stage_hash_dir).expanduser())
    return 0


def _suggest_k_for_rows(required_rows: int) -> int:
    if required_rows <= 0:
        return 0
    k = 1
    while (1 << k) < required_rows:
        k += 1
        if k > 64:
            break
    return k


def _command_suggest_k(args: argparse.Namespace) -> int:
    stage_path = Path(args.stage_record).expanduser()
    if stage_path.is_dir():
        candidates = sorted(stage_path.glob("stage*.json"))
        if not candidates:
            raise FileNotFoundError(f"目录下找不到 stage*.json: {stage_path}")
        paths = candidates
    else:
        if not stage_path.exists():
            raise FileNotFoundError(f"stage 记录不存在: {stage_path}")
        paths = [stage_path]

    overhead = int(args.overhead)
    safety = int(args.safety)
    required_peak = 0
    required_rows = 0
    max_file = None
    max_stage = None
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        peak = int(payload.get("peak_row_offset") or 0)
        rows_used_raw = payload.get("rows_used")
        rows_used = int(rows_used_raw) if rows_used_raw is not None else 0
        stage_index = payload.get("stage_index")
        # stage*.json 里的 rows 通常是 2^k（电路总行数），不能用来反推“真实需要的最小 K”。
        # 我们以 peak_row_offset（最后写入行号）为主；若存在 rows_used（真实使用行数）才作为补充。
        needed = peak + 1
        if rows_used > 0:
            needed = max(needed, rows_used)
        needed = max(0, needed + overhead + safety)
        if needed > required_rows:
            required_rows = needed
            required_peak = peak
            max_file = path
            max_stage = stage_index

    k = _suggest_k_for_rows(required_rows)
    result = {
        "required_rows": required_rows,
        "peak_row_offset": required_peak,
        "overhead": overhead,
        "safety": safety,
        "suggest_k": k,
        "max_stage_index": max_stage,
        "max_stage_file": str(max_file) if max_file else None,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="StageSpec 辅助工具")
    sub = parser.add_subparsers(dest="command", required=True)

    emit = sub.add_parser("emit", help="根据 witness 生成 StageSpec JSON")
    emit.add_argument("--witness", required=True, help="ProxyZK witness JSON 路径")
    emit.add_argument("--onnx", help="可选：关联 ONNX 模型，用于存在性校验")
    emit.add_argument("--output", help="输出 StageSpec 路径；缺省为 <witness>_stage_spec.json")
    emit.add_argument("--kind", default="inference", choices=["inference", "training", "mutual"], help="StageSpec 类型")
    emit.add_argument("--stage-chunk", type=int, help="覆盖阶段切分（等同 PROXYZK_STAGE_CHUNK）")
    emit.add_argument(
        "--patch-per-layer",
        action="store_true",
        help="兼容参数：与 Rust `stage-spec --patch-per-layer` 保持一致，目前仅用于接受脚本传参",
    )
    emit.add_argument(
        "--stage-use-tiles",
        choices=["true", "false", "auto"],
        help="是否启用 tile 模式 (true/false/auto)",
    )

    verify = sub.add_parser("verify-chain", help="校验 stage_hash_records 目录的 Poseidon 链")
    verify.add_argument("--stage-hash-dir", required=True, help="stage_hash_records 目录")

    suggest = sub.add_parser("suggest-k", help="根据 stage 记录反推最小可用 K")
    suggest.add_argument(
        "--stage-record",
        required=True,
        help="stageXX.json 路径，或包含 stage*.json 的目录",
    )
    suggest.add_argument(
        "--overhead",
        type=int,
        default=4096,
        help="额外预留行数（默认 4096）",
    )
    suggest.add_argument(
        "--safety",
        type=int,
        default=256,
        help="安全裕量（默认 256）",
    )

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "emit":
        return _command_emit(args)
    if args.command == "verify-chain":
        return _command_verify(args)
    if args.command == "suggest-k":
        return _command_suggest_k(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
