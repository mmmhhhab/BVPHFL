#!/usr/bin/env python3
"""Post-process inference witness files so they match circuit expectations."""

from __future__ import annotations

import argparse
import json
import os
import sys
import math
from pathlib import Path
from functools import reduce
import operator
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import onnx  # type: ignore
    from onnx import numpy_helper  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    onnx = None  # type: ignore
    numpy_helper = None  # type: ignore


VIEW_LAYER_TYPES = {
    "Reshape",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
    "Transpose",
    "Identity",
    "View",
    "Expand",
}

NORM_LAYER_TYPES = {
    "instancenorm",
    "instancenormalization",
    "groupnorm",
    "layernorm",
}

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage_spec_utils import (  # noqa: E402
    emit_stage_spec_for_witness,
    relative_stage_spec_path,
)

RELU_LAYER_TYPES = {"relu", "reluactivation"}
ELEMENTWISE_LAYER_TYPES = {"add", "sub", "mul", "div"}
DEFAULT_WEIGHT_SCALE = 1024
DEFAULT_RELU_LUT_HALF_RANGE = 4096
MAX_RELU_LUT_HALF_RANGE = 32768


def _relu_lut_half_range_from_env() -> int:
    raw = os.getenv("PROXYZK_RELU_LUT_HALF_RANGE")
    if raw is not None:
        try:
            value = int(raw.strip())
            if value > 0:
                return min(value, MAX_RELU_LUT_HALF_RANGE)
        except ValueError:
            pass
    return DEFAULT_RELU_LUT_HALF_RANGE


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


def _collect_relu_ranges_from_witness_payload(
    payload: Dict,
) -> Tuple[List[Dict[str, int]], Optional[int], Optional[int]]:
    ranges: List[Dict[str, int]] = []
    global_min: Optional[int] = None
    global_max: Optional[int] = None
    layers = payload.get("layers", []) or []
    for idx, layer in enumerate(layers):
        layer_type = str(layer.get("type", "") or layer.get("layer_type", ""))
        base = layer_type.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
        if base not in RELU_LAYER_TYPES and base != "relu":
            continue
        raw_values = (
            layer.get("raw_input")
            or layer.get("input")
            or layer.get("output")
            or []
        )
        ints: List[int] = []
        for value in raw_values:
            if isinstance(value, (int, float)):
                ints.append(int(round(value)))
        if not ints:
            continue
        local_min = min(ints)
        local_max = max(ints)
        ranges.append(
            {
                "layer": str(layer.get("name", "relu")),
                "min": local_min,
                "max": local_max,
                "range_count": 1,
            }
        )
        global_min = local_min if global_min is None else min(global_min, local_min)
        global_max = local_max if global_max is None else max(global_max, local_max)

        # Also include upstream layer output range (common: Linear/Conv -> ReLU).
        if idx > 0 and isinstance(layers[idx - 1], dict):
            prev = layers[idx - 1]
            prev_values = prev.get("raw_output") or prev.get("output") or []
            prev_ints: List[int] = []
            for value in prev_values:
                if isinstance(value, (int, float)):
                    prev_ints.append(int(round(value)))
            if prev_ints:
                prev_min = min(prev_ints)
                prev_max = max(prev_ints)
                global_min = prev_min if global_min is None else min(global_min, prev_min)
                global_max = prev_max if global_max is None else max(global_max, prev_max)
    return ranges, global_min, global_max


def _fallback_ensure_lookup_meta(
    witness_path: Path,
    lookup_meta_path: Path,
    quant_scale: int,
    *,
    witness_payload: Optional[Dict] = None,
    logger=None,
) -> Optional[Dict]:
    witness_path = Path(witness_path)
    lookup_meta_path = Path(lookup_meta_path)
    if not witness_path.exists():
        if logger:
            logger.warning("[LookupMeta] witness 不存在，无法注入 lookup_meta: %s", witness_path)
        return witness_payload
    if witness_payload is None:
        try:
            witness_payload = json.loads(witness_path.read_text(encoding="utf-8"))
        except Exception as exc:
            if logger:
                logger.warning("[LookupMeta] 读取 witness 失败: %s", exc)
            return None
    ranges, gmin, gmax = _collect_relu_ranges_from_witness_payload(witness_payload)
    input_scale = max(1, int(quant_scale or 1))
    if gmin is None or gmax is None:
        if logger:
            logger.info("[LookupMeta] witness 中没有 ReLU 层，跳过 lookup_meta 注入")
        return witness_payload
    buffer = max(2048, 2 * input_scale)
    min_input = int(gmin - buffer)
    max_input = int(gmax + buffer)
    half = _relu_lut_half_range_from_env()
    clamp_min = -half
    clamp_max = half - 1
    clamped = False
    if min_input < clamp_min:
        min_input = clamp_min
        clamped = True
    if max_input > clamp_max:
        max_input = clamp_max
        clamped = True
    if ranges:
        for entry in ranges:
            entry_min = int(entry.get("min", 0))
            entry_max = int(entry.get("max", 0))
            entry_min = int(entry_min - buffer)
            entry_max = int(entry_max + buffer)
            if entry_min < clamp_min:
                entry_min = clamp_min
                clamped = True
            if entry_max > clamp_max:
                entry_max = clamp_max
                clamped = True
            entry["min"] = entry_min
            entry["max"] = entry_max
            entry["range_count"] = max(1, int(entry.get("range_count", 1)))
    if min_input > max_input:
        # 兜底：保持一个最小有效区间，避免生成非法 LUT meta。
        min_input, max_input = clamp_min, clamp_max
        clamped = True
    lookup_meta_payload = {
        "version": 1,
        "scale": 1,
        "input_scale": input_scale,
        "min_input": min_input,
        "max_input": max_input,
        "debug_relu_ranges": ranges or None,
    }
    lookup_meta_path.parent.mkdir(parents=True, exist_ok=True)
    lookup_meta_path.write_text(
        json.dumps(lookup_meta_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    try:
        relative = os.path.relpath(lookup_meta_path, witness_path.parent)
    except Exception:
        relative = str(lookup_meta_path)
    witness_payload["lookup_meta"] = relative.replace("\\", "/")
    witness_path.write_text(json.dumps(witness_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if logger:
        if clamped:
            logger.warning(
                "[LookupMeta] ReLU LUT 范围已按 half_range=%s clamp 到 [%s, %s]；如需更大范围请设置 PROXYZK_RELU_LUT_HALF_RANGE",
                half,
                min_input,
                max_input,
            )
        logger.info(
            "[LookupMeta] ✅ 写入 ReLU 查表：%s (range=[%s, %s], scale=%s, input_scale=%s)",
            lookup_meta_path,
            min_input,
            max_input,
            1,
            input_scale,
        )
    else:
        if clamped:
            print(
                f"[LookupMeta] ⚠️  ReLU LUT 范围已按 half_range={half} clamp 到 [{min_input}, {max_input}]；如需更大范围请设置 PROXYZK_RELU_LUT_HALF_RANGE"
            )
        print(
            f"[LookupMeta] ✅ 写入 ReLU 查表：{lookup_meta_path} (range=[{min_input}, {max_input}], scale=1, input_scale={input_scale})"
        )
    return witness_payload


def _to_float_list(values: List[float | int]) -> List[float]:
    return [float(v) for v in values]


def _select_vector(layer: Dict, keys) -> tuple[list | None, Optional[str]]:
    for key in keys:
        value = layer.get(key)
        if isinstance(value, list):
            return value, key
    return None, None


def _normalize_shape(shape) -> Optional[List[int]]:
    if not shape:
        return None
    norm = []
    for dim in shape:
        if isinstance(dim, (int, float)):
            value = int(dim)
        else:
            return None
        if value <= 0:
            return None
        norm.append(value)
    return norm


def _ravel_index(coords: List[int], shape: List[int]) -> int:
    idx = 0
    for coord, dim in zip(coords, shape):
        idx = idx * dim + coord
    return idx


def _unravel_index(idx: int, shape: List[int]) -> Optional[List[int]]:
    coords = [0] * len(shape)
    for pos in range(len(shape) - 1, -1, -1):
        dim = shape[pos]
        if dim <= 0:
            return None
        coords[pos] = idx % dim
        idx //= dim
    if idx != 0:
        return None
    return coords


def _reshape_quantized_tensor(values: List[int], shape_raw) -> Optional[np.ndarray]:
    shape = _normalize_shape(shape_raw)
    if not shape:
        return None
    total = reduce(operator.mul, shape, 1)
    if total <= 0 or total != len(values):
        return None
    try:
        array = np.asarray(values, dtype=np.int64)
        return array.reshape(shape)
    except Exception:
        return None


def _coerce_int_value(value) -> Optional[int]:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, float):
        if math.isinf(value) or math.isnan(value):
            return None
        return int(round(value))
    return None


def _resolve_pool_tuple(attrs: Dict, key: str, fallback: Tuple[int, int]) -> Tuple[int, int]:
    raw = (attrs or {}).get(key)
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
    attrs: Dict,
    input_hw: Tuple[int, int],
    output_hw: Tuple[int, int],
    kernel: Tuple[int, int],
    stride: Tuple[int, int],
    dilations: Tuple[int, int],
) -> Tuple[int, int, int, int]:
    pads = (attrs or {}).get("pads")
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
    auto_pad = str((attrs or {}).get("auto_pad") or "").upper()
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


def _compute_maxpool_selected_indices(layer: Dict, logger=None) -> Optional[List[int]]:
    attrs = layer.get("attrs") or {}
    raw_input = layer.get("raw_input") or layer.get("input") or []
    raw_output = layer.get("raw_output") or layer.get("output") or []
    if not isinstance(raw_input, list) or not isinstance(raw_output, list):
        return None
    input_arr = _reshape_quantized_tensor(raw_input, layer.get("input_shape"))
    output_arr = _reshape_quantized_tensor(raw_output, layer.get("output_shape"))
    if input_arr is None or output_arr is None:
        return None
    if input_arr.ndim != 4 or output_arr.ndim != 4:
        return None
    if input_arr.shape[0] != output_arr.shape[0] or input_arr.shape[1] != output_arr.shape[1]:
        return None
    batch, channels, in_h, in_w = map(int, input_arr.shape)
    _, _, out_h, out_w = map(int, output_arr.shape)
    kernel = _resolve_pool_tuple(attrs, "kernel_shape", (1, 1))
    stride = _resolve_pool_tuple(attrs, "strides", (1, 1))
    dilations = _resolve_pool_tuple(attrs, "dilations", (1, 1))
    pads = _resolve_pool_padding(attrs, (in_h, in_w), (out_h, out_w), kernel, stride, dilations)
    kernel_area = kernel[0] * kernel[1]
    if kernel_area <= 0:
        return None
    pad_top, _, pad_left, _ = pads
    neg_inf = -1 << 40
    selected: List[int] = []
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
                                val = int(input_arr[n, c, ih, iw])
                            if val > best_val:
                                best_val = val
                                best_idx = local
                            local += 1
                    expected = int(output_arr[n, c, oh, ow])
                    if logger and best_val != expected:
                        logger.debug(
                            "[repair] MaxPool %s mismatch (n=%d c=%d oh=%d ow=%d): expected=%d actual=%d",
                            layer.get("name", "maxpool"),
                            n,
                            c,
                            oh,
                            ow,
                            expected,
                            best_val,
                        )
                    selected.append(best_idx)
    return selected


def _fix_maxpool_layer(layer: Dict, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "")
    base = layer_type.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
    if base not in {"maxpool", "maxpool2d"}:
        return False
    changed = False
    if "raw_input" not in layer and isinstance(layer.get("input"), list):
        layer["raw_input"] = list(layer["input"])
        changed = True
    if "raw_output" not in layer and isinstance(layer.get("output"), list):
        layer["raw_output"] = list(layer["output"])
        changed = True
    if not layer.get("selected_indices"):
        selected = _compute_maxpool_selected_indices(layer, logger)
        if selected:
            layer["selected_indices"] = selected
            changed = True
    return changed

def _apply_transpose(values: List[int], input_shape_raw, perm_raw) -> Optional[List[int]]:
    input_shape = _normalize_shape(input_shape_raw)
    if not input_shape:
        return None
    total = reduce(operator.mul, input_shape, 1)
    if len(values) != total:
        return None
    rank = len(input_shape)
    if not perm_raw:
        perm = list(reversed(range(rank)))
    else:
        perm = [int(p) for p in perm_raw]
    if len(perm) != rank:
        return None
    if sorted(perm) != list(range(rank)):
        return None
    output_shape = [input_shape[p] for p in perm]
    patched = [0] * len(values)
    for dst in range(len(values)):
        coords_out = _unravel_index(dst, output_shape)
        if coords_out is None:
            return None
        coords_in = [0] * rank
        for axis, coord in enumerate(coords_out):
            coords_in[perm[axis]] = coord
        src_idx = _ravel_index(coords_in, input_shape)
        patched[dst] = values[src_idx]
    return patched


def _fix_view_layer(layer: Dict, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "")
    base = layer_type.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    if base not in VIEW_LAYER_TYPES:
        return False
    inputs, _ = _select_vector(layer, ("input", "inputs", "raw_input"))
    outputs, output_key = _select_vector(layer, ("output", "outputs", "raw_output"))
    if inputs is None:
        return False
    patched: Optional[List[int]] = None
    base_lower = base.lower()
    if base_lower == "transpose":
        attrs = layer.get("attrs") or {}
        perm = attrs.get("perm")
        patched = _apply_transpose(inputs, layer.get("input_shape"), perm)
        if patched is None:
            if logger:
                logger.warning(
                    "[repair] 无法根据 perm 修补 Transpose 层 %s", layer.get("name")
                )
            return False
    else:
        if outputs is not None and len(outputs) == len(inputs) and outputs == inputs:
            return False
        patched = list(inputs)
    if outputs is not None and patched == outputs:
        return False
    patched_list = list(patched)
    layer["output"] = patched_list
    if output_key and output_key != "output":
        layer[output_key] = patched_list
    if "raw_output" in layer and output_key != "raw_output":
        layer["raw_output"] = patched_list
    attrs = layer.get("attrs") or {}
    attrs["quant_passthrough"] = True
    attrs["view_identity"] = True
    layer["attrs"] = attrs
    if logger:
        logger.debug("[repair] view layer %s output <- canonical reorder", layer.get("name"))
    return True


def _maybe_fill_instance_norm_affine(
    layer: Dict,
    attrs: Dict,
    logger=None,
    *,
    force: bool = False,
) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in {"instancenorm", "instancenormalization"}:
        return False
    channel_mean = attrs.get("channel_mean")
    channel_inv_std = attrs.get("channel_inv_std")
    if not channel_mean or not channel_inv_std:
        return False
    channels = len(channel_mean)
    if channels == 0 or len(channel_inv_std) != channels:
        return False
    outputs = layer.get("output") or []
    total_outputs = len(outputs)
    if total_outputs == 0:
        shape = _normalize_shape(layer.get("output_shape"))
        if shape:
            total_outputs = reduce(operator.mul, shape, 1)
    if total_outputs <= 0 or total_outputs % channels != 0:
        return False
    existing_scale = attrs.get("channel_scale") or []
    existing_shift = attrs.get("channel_shift") or []
    if not force and len(existing_scale) == total_outputs and len(existing_shift) == total_outputs:
        return False
    gamma = attrs.get("gamma")
    beta = attrs.get("beta")
    if not isinstance(gamma, list) or len(gamma) != channels:
        gamma = [1.0] * channels
    else:
        gamma = [float(v) for v in gamma]
    if not isinstance(beta, list) or len(beta) != channels:
        beta = [0.0] * channels
    else:
        beta = [float(v) for v in beta]
    channel_size = total_outputs // channels
    scale_entries: List[float] = []
    shift_entries: List[float] = []
    for idx in range(channels):
        scale_val = float(gamma[idx]) * float(channel_inv_std[idx])
        shift_val = float(beta[idx]) - float(channel_mean[idx]) * scale_val
        scale_entries.extend([scale_val] * channel_size)
        shift_entries.extend([shift_val] * channel_size)
    attrs["channel_scale"] = scale_entries
    attrs["channel_shift"] = shift_entries
    if logger:
        logger.debug(
            "[repair] norm layer %s channel_scale/channel_shift 填充 (%s 元素)",
            layer.get("name"),
            total_outputs,
        )
    return True


def _ensure_vector_length(values, expected: int, fill_value: float) -> tuple[Optional[List[float]], bool]:
    if expected <= 0 or not isinstance(values, list):
        return None, False
    arr = [float(v) for v in values]
    if not arr:
        arr = [float(fill_value)]
    mutated = False
    if len(arr) < expected:
        arr.extend([arr[-1]] * (expected - len(arr)))
        mutated = True
    elif len(arr) > expected:
        arr = arr[:expected]
        mutated = True
    return arr, mutated


def _resize_instance_norm_vectors(layer: Dict, attrs: Dict, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in {"instancenorm", "instancenormalization"}:
        return False
    shape = _normalize_shape(layer.get("output_shape"))
    if not shape or len(shape) < 2:
        return False
    channels = max(0, int(shape[1]))
    if channels <= 0:
        return False
    channel_size = max(1, reduce(operator.mul, shape[2:], 1))
    total_outputs = channels * channel_size
    changed = False
    channel_keys = [
        ("channel_mean", 0.0),
        ("running_mean", 0.0),
        ("channel_var", 0.0),
        ("running_var", 0.0),
        ("channel_var_eps", 0.0),
        ("channel_sqrt_var_eps", 1.0),
        ("channel_inv_std", 1.0),
        ("channel_inv_var_eps", 1.0),
    ]
    for key, fill in channel_keys:
        vec = attrs.get(key)
        if vec is None:
            continue
        resized, mutated = _ensure_vector_length(vec, channels, fill)
        if resized is not None:
            attrs[key] = resized
        if mutated:
            changed = True
    scale_keys = [("channel_scale", 1.0), ("channel_shift", 0.0)]
    for key, fill in scale_keys:
        vec = attrs.get(key)
        if vec is None:
            continue
        resized, mutated = _ensure_vector_length(vec, total_outputs, fill)
        if resized is not None:
            attrs[key] = resized
        if mutated:
            changed = True
    if changed and logger:
        logger.debug(
            "[repair] norm layer %s 对齐 InstanceNorm 向量长度 (channels=%s, elements=%s)",
            layer.get("name"),
            channels,
            total_outputs,
        )
    return changed


def _extract_quantized_inputs(layer: Dict) -> Optional[List[int]]:
    keys = ("input", "inputs", "raw_input", "raw_inputs")
    for key in keys:
        values = layer.get(key)
        if not isinstance(values, list) or not values:
            continue
        ints: List[int] = []
        for value in values:
            if isinstance(value, int):
                ints.append(int(value))
            elif isinstance(value, float):
                ints.append(int(round(value)))
            else:
                ints = []
                break
        if ints:
            return ints
    return None


def _resolve_instance_norm_channels(layer: Dict, attrs: Dict) -> Optional[int]:
    shape = _normalize_shape(layer.get("output_shape") or layer.get("input_shape"))
    if shape and len(shape) >= 2:
        channels = int(shape[1])
        if channels > 0:
            return channels
    for key in (
        "channel_mean",
        "channel_var",
        "channel_inv_std",
        "channel_var_eps",
        "gamma",
        "beta",
    ):
        vec = attrs.get(key)
        if isinstance(vec, list) and vec:
            return len(vec)
    return None


def _sanitize_variance_vector(
    values: List[float], epsilon: float, quant_scale: int
) -> Tuple[List[float], List[float], List[float], List[float]]:
    try:
        eps_value = float(epsilon)
    except (TypeError, ValueError):
        eps_value = 1e-5
    if eps_value <= 0.0:
        eps_value = 1e-5
    weight_scale = float(_weight_scale_from_env())
    scale_floor = 1.0 / weight_scale if weight_scale > 0 else 0.0
    min_positive = max(eps_value, scale_floor)
    scale = float(max(1, int(quant_scale)))
    scale_sq = scale * scale if scale > 0 else 0.0
    var_clamped: List[float] = []
    for value in values:
        safe = max(float(value), 0.0)
        if scale_sq > 0:
            safe = round(safe * scale_sq) / scale_sq
            if safe < 0.0:
                safe = 0.0
        var_clamped.append(max(safe, min_positive))
    var_eps = [max(val + eps_value, min_positive) for val in var_clamped]
    sqrt_vals: List[float] = []
    inv_std: List[float] = []
    fallback = math.sqrt(min_positive)
    for value in var_eps:
        sqrt_val = math.sqrt(value) if value > 0 else fallback
        if sqrt_val <= 0:
            sqrt_val = fallback
        sqrt_vals.append(sqrt_val)
        inv_std.append(1.0 / sqrt_val if sqrt_val > 0 else (1.0 / fallback if fallback > 0 else 1.0))
    return var_clamped, var_eps, sqrt_vals, inv_std


def _recompute_instance_norm_stats(
    layer: Dict,
    attrs: Dict,
    quant_scale: int,
    logger=None,
) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in {"instancenorm", "instancenormalization"}:
        return False
    ints = _extract_quantized_inputs(layer)
    if not ints:
        return False
    channels = _resolve_instance_norm_channels(layer, attrs)
    if not channels or channels <= 0:
        return False
    total_values = len(ints)
    if total_values % channels != 0:
        if logger:
            logger.warning(
                "[repair] norm layer %s 输入长度 %s 无法被 channels=%s 整除",
                layer.get("name"),
                total_values,
                channels,
            )
        return False
    channel_size = total_values // channels
    if channel_size <= 0:
        return False
    scale = float(max(1, int(quant_scale)))
    inv_scale = 1.0 / scale
    inv_scale_sq = inv_scale * inv_scale
    epsilon = attrs.get("epsilon") or attrs.get("eps") or attrs.get("epsilon_value") or 1e-5
    try:
        epsilon_value = float(epsilon)
    except (TypeError, ValueError):
        epsilon_value = 1e-5
    sums: List[int] = []
    sums_sq: List[int] = []
    means: List[float] = []
    raw_vars: List[float] = []
    for channel in range(channels):
        start = channel * channel_size
        end = start + channel_size
        segment = ints[start:end]
        if len(segment) != channel_size:
            return False
        channel_sum = int(sum(segment))
        channel_sum_sq = int(sum(value * value for value in segment))
        sums.append(channel_sum)
        sums_sq.append(channel_sum_sq)
        float_sum = channel_sum * inv_scale
        float_sum_sq = channel_sum_sq * inv_scale_sq
        mean = float_sum / float(channel_size)
        means.append(mean)
        avg_sq = float_sum_sq / float(channel_size)
        var = max(avg_sq - mean * mean, 0.0)
        raw_vars.append(var)
    var_clamped, var_eps, sqrt_vals, inv_std = _sanitize_variance_vector(
        raw_vars, epsilon_value, quant_scale
    )
    inv_var_eps = [0.0 if math.isclose(val, 0.0) else 1.0 / (val * val) for val in inv_std]
    attrs["channel_mean"] = means
    attrs["running_mean"] = means[:]
    attrs["channel_var"] = var_clamped
    attrs["running_var"] = var_clamped[:]
    attrs["channel_var_eps"] = var_eps
    attrs["channel_sqrt_var_eps"] = sqrt_vals
    attrs["channel_inv_std"] = inv_std
    attrs["channel_inv_var_eps"] = inv_var_eps
    attrs["channel_sum_quantized"] = sums
    attrs["channel_sum_sq_quantized"] = sums_sq
    attrs["stats_locked"] = True
    if logger:
        logger.debug(
            "[repair] norm layer %s 重算 InstanceNorm 统计 (channels=%s, channel_size=%s)",
            layer.get("name"),
            channels,
            channel_size,
        )
    return True


def _clamp_norm_variance(layer_name: str, attrs: Dict, logger=None) -> bool:
    channel_var = attrs.get("channel_var")
    if not channel_var:
        return False
    epsilon = attrs.get("epsilon") or attrs.get("eps") or attrs.get("epsilon_value")
    try:
        eps_value = float(epsilon) if epsilon is not None else 1e-5
    except (TypeError, ValueError):
        eps_value = 1e-5
    eps_value = max(eps_value, 1e-9)
    weight_scale = float(_weight_scale_from_env())
    scale_floor = 1.0 / weight_scale if weight_scale > 0 else 0.0
    min_positive = max(eps_value, scale_floor)
    clamped_var: List[float] = []
    changed = False
    for value in channel_var:
        val = float(value)
        if val <= min_positive:
            val = min_positive
            changed = True
        clamped_var.append(val)
    missing_stats = (
        attrs.get("channel_sqrt_var_eps") is None
        or attrs.get("channel_inv_std") is None
        or attrs.get("channel_inv_var_eps") is None
    )
    if not changed and not missing_stats:
        return False
    var_eps: List[float] = []
    sqrt_vals: List[float] = []
    inv_std: List[float] = []
    inv_var_eps: List[float] = []
    for val in clamped_var:
        veps = max(val + eps_value, min_positive)
        var_eps.append(veps)
        sqrt_val = math.sqrt(veps) if veps > 0 else math.sqrt(eps_value)
        if sqrt_val <= 0:
            sqrt_val = math.sqrt(eps_value)
        sqrt_vals.append(sqrt_val)
        inv = 1.0 / sqrt_val if sqrt_val > 0 else 1.0
        inv_std.append(inv)
        inv_var_eps.append(0.0 if math.isclose(inv, 0.0) else 1.0 / (inv * inv))
    attrs["channel_var"] = clamped_var
    attrs["running_var"] = list(clamped_var)
    attrs["channel_var_eps"] = var_eps
    attrs["channel_sqrt_var_eps"] = sqrt_vals
    attrs["channel_inv_std"] = inv_std
    attrs["channel_inv_var_eps"] = inv_var_eps
    if logger:
        logger.debug(
            "[repair] norm layer %s variance clamp: eps=%s",
            layer_name,
            eps_value,
        )
    attrs.pop("channel_scale", None)
    attrs.pop("channel_shift", None)
    return True


def _inject_instance_norm_quant_stats(layer: Dict, attrs: Dict, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in {"instancenorm", "instancenormalization"}:
        return False
    shape = _normalize_shape(layer.get("output_shape"))
    if not shape or len(shape) < 2:
        return False
    channels = max(0, int(shape[1]))
    if channels <= 0:
        return False
    channel_size = max(1, reduce(operator.mul, shape[2:], 1))
    total = channels * channel_size
    raw_input = layer.get("input") or []
    if not isinstance(raw_input, list) or len(raw_input) != total:
        return False
    ints: List[int] = []
    for value in raw_input:
        if isinstance(value, int):
            ints.append(int(value))
        elif isinstance(value, float):
            ints.append(int(round(value)))
        else:
            return False
    sums: List[int] = []
    sum_sq: List[int] = []
    for idx in range(channels):
        start = idx * channel_size
        segment = ints[start : start + channel_size]
        if len(segment) != channel_size:
            return False
        channel_sum = sum(segment)
        channel_sq = sum(val * val for val in segment)
        sums.append(channel_sum)
        sum_sq.append(channel_sq)
    attrs["channel_sum_quantized"] = sums
    attrs["channel_sum_sq_quantized"] = sum_sq
    if logger:
        logger.debug(
            "[repair] norm layer %s 写入 channel_sum_quantized/channel_sum_sq_quantized (channels=%s, channel_size=%s)",
            layer.get("name"),
            channels,
            channel_size,
        )
    return True


def _fix_norm_layer(layer: Dict, quant_scale: int, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in NORM_LAYER_TYPES:
        return False
    attrs = layer.setdefault("attrs", {})
    patched = False
    force_affine = False
    if _recompute_instance_norm_stats(layer, attrs, quant_scale, logger):
        force_affine = True
        patched = True
    if _resize_instance_norm_vectors(layer, attrs, logger):
        patched = True
    if _clamp_norm_variance(layer.get("name", "norm"), attrs, logger):
        patched = True
    if _inject_instance_norm_quant_stats(layer, attrs, logger):
        patched = True
    channel_var = attrs.get("channel_var")
    channel_inv_std = attrs.get("channel_inv_std")
    if channel_var and channel_inv_std:
        need_var_eps = not (attrs.get("channel_var_eps") and attrs.get("channel_inv_var_eps"))
        if need_var_eps:
            epsilon = attrs.get("epsilon") or attrs.get("eps") or attrs.get("epsilon_value")
            try:
                eps_value = float(epsilon) if epsilon is not None else 1e-5
            except (TypeError, ValueError):
                eps_value = 1e-5
            var_eps = [float(v) + eps_value for v in channel_var]
            inv_var_eps: List[float] = []
            for inv in channel_inv_std:
                inv_val = float(inv)
                if math.isclose(inv_val, 0.0):
                    inv_var_eps.append(0.0)
                else:
                    inv_var_eps.append(1.0 / (inv_val * inv_val))
            attrs["channel_var_eps"] = var_eps
            attrs["channel_inv_var_eps"] = inv_var_eps
            patched = True
            if logger:
                logger.debug("[repair] norm layer %s var_eps 更新", layer.get("name"))
    if _maybe_fill_instance_norm_affine(layer, attrs, logger, force=force_affine):
        patched = True
    return patched


def _fix_relu_layer(layer: Dict, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in RELU_LAYER_TYPES:
        return False
    raw_in = layer.get("raw_input") or []
    if not isinstance(raw_in, list) or not raw_in:
        return False
    expected = [int(v) if isinstance(v, int) else int(float(v)) for v in raw_in]
    expected = [max(v, 0) for v in expected]
    raw_out = layer.get("raw_output") or []
    if raw_out == expected:
        return False
    layer["raw_output"] = expected
    if logger:
        logger.debug("[repair] relu layer %s raw_output 重写", layer.get("name"))
    return True


def _truncate_div_int(numerator: int, denom: int) -> int:
    if denom == 0:
        raise ZeroDivisionError("division by zero in integer elementwise op")
    if numerator == 0:
        return 0
    neg = (numerator < 0) ^ (denom < 0)
    quotient = abs(numerator) // abs(denom)
    return -quotient if neg else quotient


def _broadcast_vector(values: List[int], target_len: int) -> Optional[List[int]]:
    if target_len <= 0:
        return None
    filtered = [int(v) for v in values]
    if not filtered:
        return None
    if len(filtered) == target_len:
        return filtered
    if len(filtered) == 1:
        return [filtered[0]] * target_len
    if target_len % len(filtered) == 0:
        repeat = target_len // len(filtered)
        expanded: List[int] = []
        for value in filtered:
            expanded.extend([value] * repeat)
        return expanded
    return None


def _integerize_elementwise_outputs(
    base: str, operands: List[List[int]], quant_scale: int
) -> Optional[List[int]]:
    if quant_scale <= 0:
        return None
    if not operands or len(operands[0]) == 0:
        return None
    target_len = len(operands[0])
    for operand in operands[1:]:
        if len(operand) != target_len:
            return None
    result = operands[0][:]
    for operand in operands[1:]:
        for idx, rhs in enumerate(operand):
            lhs = result[idx]
            if base == "add":
                result[idx] = lhs + rhs
            elif base == "sub":
                result[idx] = lhs - rhs
            elif base == "mul":
                result[idx] = _truncate_div_int(lhs * rhs, quant_scale)
            elif base == "div":
                result[idx] = _truncate_div_int(lhs * quant_scale, rhs)
            else:
                return None
    return result


def _fix_elementwise_layer(layer: Dict, quant_scale: int, logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "")
    base = layer_type.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
    if base not in ELEMENTWISE_LAYER_TYPES:
        return False
    output = layer.get("output")
    if not isinstance(output, list) or not output:
        return False
    target_len = len(output)
    main_input = layer.get("input")
    if not isinstance(main_input, list) or not main_input:
        return False
    operands: List[List[int]] = []
    primary = _broadcast_vector([int(v) for v in main_input], target_len)
    if primary is None:
        if logger:
            logger.warning("[repair] 元素级层 %s 输入无法广播", layer.get("name"))
        return False
    operands.append(primary)
    extra_entries = layer.get("attrs", {}).get("extra_inputs", [])
    if isinstance(extra_entries, list):
        for entry in extra_entries:
            if not isinstance(entry, dict):
                continue
            quantized = entry.get("quantized")
            if not isinstance(quantized, list) or not quantized:
                continue
            broadcasted = _broadcast_vector([int(v) for v in quantized], target_len)
            if broadcasted is None:
                if logger:
                    logger.warning(
                        "[repair] 元素级层 %s 无法广播 extra_inputs[%s]",
                        layer.get("name"),
                        entry.get("index"),
                    )
                return False
            operands.append(broadcasted)
    if len(operands) < 2:
        return False
    recomputed = _integerize_elementwise_outputs(base, operands, quant_scale)
    if recomputed is None:
        return False
    if recomputed == output:
        return False
    layer["output"] = recomputed
    attrs = layer.setdefault("attrs", {})
    attrs["integer_pipeline"] = True
    attrs["integer_pipeline_kind"] = "elementwise_fallback"
    if logger:
        logger.debug(
            "[repair] 元素级层 %s output 重写以匹配整数算子 (len=%s)",
            layer.get("name"),
            len(recomputed),
        )
    return True


def _matching_onnx_path(witness_path: Path) -> Optional[Path]:
    stem = witness_path.name
    if "inference" not in stem:
        return None
    candidate = stem.replace("inference", "model", 1)
    onnx_path = witness_path.with_name(candidate).with_suffix(".onnx")
    if onnx_path.exists():
        return onnx_path
    return None


def _quantize_constant_tensor(array, quant_scale: int) -> List[int]:
    scale = max(1, int(quant_scale))
    flat = array.flatten()
    ints: List[int] = []
    is_int = hasattr(array, "dtype") and hasattr(array.dtype, "kind") and array.dtype.kind in {"i", "u"}
    for value in flat:
        if is_int:
            ints.append(int(value))
        else:
            ints.append(int(round(float(value) * scale)))
    return ints


def _inject_missing_constant_layers(
    payload: Dict,
    witness_path: Path,
    quant_scale: int,
    logger=None,
) -> bool:
    if onnx is None or numpy_helper is None:
        return False
    onnx_path = _matching_onnx_path(witness_path)
    if onnx_path is None or not onnx_path.exists():
        return False
    try:
        model = onnx.load(str(onnx_path))
    except Exception as exc:  # pragma: no cover - best effort
        if logger:
            logger.debug("[repair] 无法加载 ONNX %s: %s", onnx_path, exc)
        return False
    layers = payload.setdefault("layers", [])
    existing = {str(layer.get("name")) for layer in layers if isinstance(layer, dict)}
    added = False
    for node in model.graph.node:
        if node.op_type != "Constant":
            continue
        node_name = node.name or (node.output[0] if node.output else "")
        if not node_name or node_name in existing:
            continue
        tensor = None
        for attr in node.attribute:
            if attr.name == "value" and attr.HasField("t"):
                try:
                    tensor = numpy_helper.to_array(attr.t)
                except Exception:  # pragma: no cover - malformed attr
                    tensor = None
                break
        if tensor is None:
            continue
        quantized = _quantize_constant_tensor(tensor, quant_scale)
        layer_entry = {
            "name": node_name,
            "type": "Constant",
            "input_shape": [],
            "output_shape": [int(dim) for dim in getattr(tensor, "shape", [])],
            "input": [],
            "output": quantized,
            "attrs": {"value": quantized},
        }
        layers.append(layer_entry)
        existing.add(node_name)
        added = True
        if logger:
            logger.debug("[repair] 注入缺失 Constant 层 %s (len=%d)", node_name, len(quantized))
    return added


def _default_lookup_path(witness_path: Path) -> Optional[Path]:
    stem = witness_path.stem
    if "inference_client" in stem and "_round" in stem:
        try:
            prefix, suffix = stem.split("inference_client", 1)
            client_part, round_part = suffix.split("_round")
            client_id = int(client_part)
            round_str = ""
            for ch in round_part:
                if ch.isdigit():
                    round_str += ch
                else:
                    break
            round_id = int(round_str)
        except Exception:
            return None
        return witness_path.parent / f"round_{round_id}_client_{client_id}_relu_table.json"
    return None


def _lookup_path_for_witness(witness_path: Path) -> Optional[Path]:
    """Pick a lookup_meta output path for a specific inference witness.

    `model/proof_proxyzk` may contain multiple inference artifacts for the same (client, round),
    e.g. patch/tile witnesses like `*_patch...json`. If we always map them to
    `round_{r}_client_{c}_relu_table.json`, they will overwrite each other and break proving
    (ReLU LUT range mismatch).
    """
    name = witness_path.name
    if name.endswith("_stage_spec.json"):
        return None
    stem = witness_path.stem
    if "_patch" in stem:
        return witness_path.parent / f"{stem}_relu_table.json"
    return _default_lookup_path(witness_path)


def _load_lookup_helper(logger=None):
    try:
        import trainer  # type: ignore
    except Exception as exc:  # pragma: no cover - runtime safeguard
        message = f"[repair] trainer 模块不可用，使用内置 fallback：{exc}"
        if logger:
            logger.info(message)
        else:
            print(message)
        return _fallback_ensure_lookup_meta
    return trainer.ensure_inference_lookup_meta  # type: ignore[attr-defined]


def process_witness(
    witness_path: Path,
    *,
    quant_scale: int,
    update_relu: bool,
    lookup_fn: Optional[Callable[[Path, Path, int], None]] = None,
    logger=None,
) -> None:
    changed = False
    data = json.loads(witness_path.read_text(encoding="utf-8"))
    if _inject_missing_constant_layers(data, witness_path, quant_scale, logger):
        changed = True
    for layer in data.get("layers", []):
        if _fix_maxpool_layer(layer, logger):
            changed = True
        if _fix_view_layer(layer, logger):
            changed = True
        if _fix_norm_layer(layer, quant_scale, logger):
            changed = True
        if _fix_relu_layer(layer, logger):
            changed = True
        if _fix_elementwise_layer(layer, quant_scale, logger):
            changed = True
    stage_spec_changed = False
    stage_spec_path = emit_stage_spec_for_witness(
        witness_path, data.get("layers") or [], logger=logger
    )
    if stage_spec_path is not None:
        metadata = data.setdefault("metadata", {})
        rel_path = relative_stage_spec_path(stage_spec_path, witness_path)
        if metadata.get("stage_spec") != rel_path:
            metadata["stage_spec"] = rel_path
            stage_spec_changed = True

    if changed or stage_spec_changed:
        witness_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        msg = f"[repair] 更新 {witness_path.name} 的层数据"
        (logger.info(msg) if logger else print(msg))
    else:
        msg = f"[repair] {witness_path.name} 无需修改"
        (logger.info(msg) if logger else print(msg))

    if update_relu:
        lookup_path = _lookup_path_for_witness(witness_path)
        if not lookup_path:
            print(f"[repair] 无法推断 {witness_path.name} 的 lookup_meta 路径，跳过", file=sys.stderr)
        elif lookup_fn is not None:
            lookup_fn(witness_path, lookup_path, quant_scale, witness_payload=data, logger=logger)
            msg = f"[repair] 已刷新 {lookup_path.name}"
            (logger.info(msg) if logger else print(msg))


def repair_witness_dir(
    dir_path: Path,
    quant_scale: int,
    *,
    update_relu: bool = False,
    lookup_fn: Optional[Callable[[Path, Path, int], None]] = None,
    logger=None,
) -> None:
    dir_path = Path(dir_path)
    if not dir_path.exists():
        raise FileNotFoundError(dir_path)
    witnesses = sorted(
        p
        for p in dir_path.glob("inference_client*_round*.json")
        if not p.name.endswith("_stage_spec.json")
    )
    if not witnesses:
        msg = f"[repair] {dir_path} 下没有 inference witness"
        (logger.warning(msg) if logger else print(msg))
        return
    helper = lookup_fn
    if helper is None and update_relu:
        helper = _load_lookup_helper(logger)
    for path in witnesses:
        try:
            process_witness(
                path,
                quant_scale=quant_scale,
                update_relu=update_relu,
                lookup_fn=helper,
                logger=logger,
            )
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            # 并行训练下其它 rank 可能正在重写/替换 witness，跳过本次并继续处理其余文件
            msg = f"[repair] 跳过并发中的 witness {path.name}: {exc}"
            (logger.warning(msg) if logger else print(msg))
            continue


def main() -> None:
    parser = argparse.ArgumentParser(description="修复 inference witness：视图 passthrough / Norm attrs / ReLU lookup")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path("model/proof_proxyzk"),
        help="包含 inference_client*_round*.json 的目录",
    )
    parser.add_argument(
        "--quant-scale",
        type=int,
        default=1024,
        help="ReLU lookup 使用的量化 scale (默认 1024)",
    )
    parser.add_argument(
        "--update-relu",
        action="store_true",
        help="是否同时刷新 round_*_relu_table.json",
    )
    args = parser.parse_args()

    try:
        repair_witness_dir(
            args.dir,
            quant_scale=args.quant_scale,
            update_relu=args.update_relu,
            lookup_fn=None,
        )
    except FileNotFoundError:
        print(f"[repair] 目录不存在：{args.dir}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
