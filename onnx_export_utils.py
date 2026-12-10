"""
增强的层信息导出工具
完整支持推理电路的所有算子，包括：
1. 点状算子（InstanceNorm/BatchNorm/Clip等）
2. 池化（MaxPool/AvgPool/GlobalAvgPool）
3. 张量重排（Flatten/Reshape/Padding等）
4. 元素级算子（Add/Sub/Mul/Div/Concat/Split等）
"""

import copy
import operator
import os
from pathlib import Path
import json
import logging
import re
from typing import Dict, Any, List, Optional, Tuple, Callable
from collections import defaultdict, deque

try:
    import torch
    import torch.nn as nn
except ImportError as exc:
    raise RuntimeError(
        "onnx_export_utils 需要安装 PyTorch，请运行 `pip install torch` 后重试。"
    ) from exc

import numpy as np

try:
    from torch.fx import symbolic_trace, Interpreter, GraphModule
    from torch.fx.node import Node as _FXNode
except ImportError:
    symbolic_trace = None
    Interpreter = None
    GraphModule = None
    _FXNode = None

_TORCH_FUNC = getattr(torch.nn, "functional", None)
_TORCH_SPECIAL = getattr(torch, "special", None)


def _fn(name: str):
    if _TORCH_FUNC is None:
        return None
    return getattr(_TORCH_FUNC, name, None)


def _special(name: str):
    if _TORCH_SPECIAL is None:
        return None
    return getattr(_TORCH_SPECIAL, name, None)


DEFAULT_WEIGHT_SCALE = 10_000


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


_TRACED_GRAPH_CACHE: Dict[type, GraphModule] = {}
FX_ONLY_TARGETS = {
    operator.getitem,
}
_tensor_getitem = getattr(torch.Tensor, "__getitem__", None)
if _tensor_getitem is not None:
    FX_ONLY_TARGETS.add(_tensor_getitem)

ELEMENTWISE_LAYER_TYPES = {"Add", "Sub", "Mul", "Div"}

# 纯重排类算子：不会改变每个元素的值，只是调整 shape
# 在量化阶段如果重复 round 可能引入 ±1 的误差，因此直接复用输入数据
VIEW_IDENTITY_LAYER_TYPES = {
    "Reshape",
    "Flatten",
    "Squeeze",
    "Unsqueeze",
    "Transpose",
    "Identity",
    "View",
    "Expand",
}


def _round_div_nearest_int(numerator: int, denom: int) -> Tuple[int, int]:
    if denom <= 0:
        raise ValueError("denom must be positive")
    half = denom // 2
    adjusted = numerator + half if numerator >= 0 else numerator - half
    # IMPORTANT:
    # Python's `//` is floor-division for negative numbers, which would bias results (e.g. -1//2 == -1).
    # We need trunc-towards-zero semantics here to match the Halo2 circuit / Rust implementation,
    # and to stay consistent with `onnx_witness_generator.py::_round_div_nearest_int`.
    if adjusted >= 0:
        quotient = adjusted // denom
    else:
        quotient = -((-adjusted) // denom)
    remainder = numerator - quotient * denom
    return quotient, remainder


def _reshape_quantized(values: List[int], shape: List[int]) -> Optional[np.ndarray]:
    if not shape:
        return None
    total = 1
    for dim in shape:
        total *= int(dim)
    arr = np.asarray(values, dtype=np.int64)
    if arr.size != total:
        return None
    target_shape = tuple(int(dim) for dim in shape)
    try:
        return arr.reshape(target_shape)
    except ValueError:
        return None


def _prepare_bias_int(weights_meta: Dict[str, Any], out_dim: int, weight_scale: int) -> np.ndarray:
    bias_raw = (weights_meta or {}).get("bias")
    if bias_raw is None:
        return np.zeros(out_dim, dtype=np.int64)
    bias_arr = np.asarray(bias_raw, dtype=np.float64)
    if bias_arr.size < out_dim:
        padded = np.zeros(out_dim, dtype=np.float64)
        padded[: bias_arr.size] = bias_arr.reshape(-1)
        bias_arr = padded
    elif bias_arr.size > out_dim:
        bias_arr = bias_arr.reshape(-1)[:out_dim]
    return np.rint(bias_arr * weight_scale).astype(np.int64)


def _parse_padding(attrs: Dict[str, Any]) -> Tuple[int, int, int, int]:
    padding = attrs.get("padding")
    if padding is None:
        return 0, 0, 0, 0
    if isinstance(padding, int):
        return padding, padding, padding, padding
    if isinstance(padding, (list, tuple)):
        values = list(padding)
        if len(values) == 4:
            return tuple(int(v) for v in values)  # type: ignore[return-value]
        if len(values) == 2:
            vert, horiz = int(values[0]), int(values[1])
            return vert, vert, horiz, horiz
        if len(values) == 1:
            v = int(values[0])
            return v, v, v, v
    return 0, 0, 0, 0


def _normalize_pair(values: Any, default: int = 1) -> Tuple[int, int]:
    if values is None:
        return default, default
    if isinstance(values, int):
        return values, values
    if isinstance(values, (list, tuple)):
        if len(values) == 0:
            return default, default
        if len(values) == 1:
            v = int(values[0])
            return v, v
        return int(values[0]), int(values[1])
    return default, default


def _integerize_linear_layer(
    record: Dict[str, Any],
    metadata: Optional[Dict[str, Any]],
    quant_scale: int,
    weight_scale: int,
    logger: Optional[logging.Logger] = None,
) -> bool:
    if not metadata:
        return False
    weights_meta = metadata.get("weights") or {}
    weight_values = weights_meta.get("weight")
    if weight_values is None:
        return False
    weight = np.asarray(weight_values, dtype=np.float64)
    if weight.ndim != 2:
        return False
    out_dim, in_dim = weight.shape
    inputs_flat = np.asarray(record.get("input", []), dtype=np.int64)
    if inputs_flat.size == 0 or inputs_flat.size % in_dim != 0:
        return False
    batch = inputs_flat.size // in_dim
    if batch != 1:
        if logger:
            logger.warning("整数 witness 仅支持 batch=1 线性层: %s", record.get("name"))
        return False
    inputs = inputs_flat.reshape(batch, in_dim)[0]
    weight_int = np.rint(weight * weight_scale).astype(np.int64)
    bias_int = _prepare_bias_int(weights_meta, out_dim, weight_scale)
    outputs: List[int] = []
    for oc in range(out_dim):
        acc = 0
        row = weight_int[oc]
        for idx in range(in_dim):
            acc += int(row[idx]) * int(inputs[idx])
        numerator = acc + int(bias_int[oc]) * quant_scale
        raw, _ = _round_div_nearest_int(numerator, weight_scale)
        outputs.append(int(raw))
    record["output"] = outputs
    attrs = record.setdefault("attrs", {})
    attrs["integer_pipeline"] = True
    return True


def _integerize_conv_layer(
    record: Dict[str, Any],
    metadata: Optional[Dict[str, Any]],
    quant_scale: int,
    weight_scale: int,
    logger: Optional[logging.Logger] = None,
) -> bool:
    if not metadata:
        return False
    weights_meta = metadata.get("weights") or {}
    weight_values = weights_meta.get("weight")
    if weight_values is None:
        return False
    weight = np.asarray(weight_values, dtype=np.float64)
    if weight.ndim != 4:
        return False
    out_channels, channels_per_group, kernel_h, kernel_w = weight.shape
    input_shape = list(record.get("input_shape") or [])
    output_shape = list(record.get("output_shape") or [])
    if len(input_shape) < 4 or len(output_shape) < 4:
        return False
    input_tensor = _reshape_quantized(record.get("input", []), input_shape)
    if input_tensor is None:
        return False
    batch = input_tensor.shape[0]
    if batch != 1 or output_shape[0] != 1:
        if logger:
            logger.warning("整数 witness 仅支持 batch=1 卷积: %s", record.get("name"))
        return False
    in_channels_total = input_tensor.shape[1]
    attrs = metadata.get("attributes") or {}
    groups = int(attrs.get("groups", 1)) or 1
    if out_channels % groups != 0 or in_channels_total % groups != 0:
        return False
    channels_per_group_input = in_channels_total // groups
    channels_per_group_weight = channels_per_group
    if channels_per_group_weight != channels_per_group_input:
        if logger:
            logger.warning(
                "卷积权重通道不匹配: weight=%s input=%s (%s)",
                channels_per_group_weight,
                channels_per_group_input,
                record.get("name"),
            )
        return False
    stride_h, stride_w = _normalize_pair(attrs.get("stride"), 1)
    dilation_h, dilation_w = _normalize_pair(attrs.get("dilation"), 1)
    pad_top, pad_bottom, pad_left, pad_right = _parse_padding(attrs)
    out_h = int(output_shape[2])
    out_w = int(output_shape[3])
    in_h = int(input_tensor.shape[2])
    in_w = int(input_tensor.shape[3])
    weight_int = np.rint(weight * weight_scale).astype(np.int64)
    bias_int = _prepare_bias_int(weights_meta, out_channels, weight_scale)
    out_channels_per_group = out_channels // groups if groups else out_channels
    results: List[int] = []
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
                for ic in range(channels_per_group_weight):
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
                            inp_val = int(input_tensor[0, in_channel, ih, iw])
                            weight_val = int(kernel[ic, kh, kw])
                            acc += inp_val * weight_val
                numerator = acc + bias_val * quant_scale
                raw, _ = _round_div_nearest_int(numerator, weight_scale)
                results.append(int(raw))
    if len(results) != int(np.prod(output_shape)):
        return False
    record["output"] = results
    attrs = record.setdefault("attrs", {})
    attrs["integer_pipeline"] = True
    return True


def _apply_integer_quantization(
    record: Dict[str, Any],
    metadata: Optional[Dict[str, Any]],
    quant_scale: int,
    weight_scale: int,
    logger: Optional[logging.Logger] = None,
) -> None:
    layer_type = (record.get("type") or "").lower()
    success = False
    if layer_type in {"gemm", "matmul", "linear"}:
        success = _integerize_linear_layer(record, metadata, quant_scale, weight_scale, logger)
    elif layer_type.startswith("conv"):
        success = _integerize_conv_layer(record, metadata, quant_scale, weight_scale, logger)
    if not success and layer_type in {"gemm", "matmul", "linear", "conv"} and logger:
        logger.debug("跳过整数 witness 对齐: %s", record.get("name"))


# ==================== ONNX导出函数 ====================

def export_model_to_onnx(
        model: nn.Module,
        dummy_input: torch.Tensor,
        onnx_path: str,
        logger=None,
        opset: int = 11,
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[Dict] = None
) -> Tuple[bool, int]:
    """
    导出PyTorch模型到ONNX格式

    Args:
        model: PyTorch模型
        dummy_input: 示例输入张量
        onnx_path: ONNX文件保存路径
        logger: 日志记录器
        opset: ONNX opset版本
        input_names: 输入节点名称列表
        output_names: 输出节点名称列表
        dynamic_axes: 动态轴配置

    Returns:
        (success: bool, layer_count: int) - 成功标志和ONNX节点数量
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    try:
        # ✅ 保存原设备
        original_device = next(model.parameters()).device

        # 确保模型在CPU上且处于评估模式
        model = model.cpu()
        model.eval()
        dummy_input = dummy_input.cpu()

        # 默认名称
        if input_names is None:
            input_names = ["input"]
        if output_names is None:
            output_names = ["output"]

        # 导出ONNX
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            opset_version=opset,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            export_params=True
        )

        # 验证并统计层数
        try:
            import onnx
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            layer_count = len(onnx_model.graph.node)
            logger.info(f"✅ ONNX导出成功: {onnx_path} ({layer_count} 层)")
            # ✅ 恢复模型到原设备
            model.to(original_device)
            return True, layer_count
        except ImportError:
            logger.warning("未安装onnx库，无法验证模型和统计层数")
            # ✅ 恢复模型到原设备
            model.to(original_device)
            return True, 0
        except Exception as e:
            logger.warning(f"ONNX模型验证失败: {e}")
            # ✅ 恢复模型到原设备
            model.to(original_device)
            return True, 0

    except Exception as e:
        logger.error(f"❌ ONNX导出失败: {e}")
        # ✅ 尝试恢复模型到原设备（如果可能）
        try:
            model.to(original_device)
        except:
            pass
        return False, 0


# ==================== 辅助函数 ====================

def get_padding_info(module) -> Optional[Dict[str, Any]]:
    """获取Padding层的详细信息"""
    if isinstance(module, (nn.ZeroPad2d, nn.ConstantPad2d)):
        padding = module.padding
        if isinstance(padding, int):
            pads = [padding] * 4
        elif isinstance(padding, tuple):
            if len(padding) == 2:
                pads = [padding[0], padding[1], padding[0], padding[1]]
            else:
                pads = list(padding)
        else:
            pads = [padding] * 4

        return {
            "pads": pads,  # [top, left, bottom, right]
            "value": getattr(module, 'value', 0.0) if isinstance(module, nn.ConstantPad2d) else 0.0
        }
    return None


def get_norm_info(module, running_stats: bool = True) -> Optional[Dict[str, Any]]:
    """获取Normalization层的完整信息（InstanceNorm/BatchNorm/GroupNorm）"""
    info = {}

    # 基本信息
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        info["type"] = "BatchNorm"
        info["num_features"] = module.num_features
        info["eps"] = float(module.eps)
        info["momentum"] = float(module.momentum) if module.momentum else 0.1
        info["affine"] = module.affine
        info["track_running_stats"] = module.track_running_stats

        # 导出权重和偏置
        if module.weight is not None:
            info["gamma"] = module.weight.detach().cpu().float().tolist()
        if module.bias is not None:
            info["beta"] = module.bias.detach().cpu().float().tolist()

        # 导出running stats（推理时使用）
        if running_stats and module.track_running_stats:
            if module.running_mean is not None:
                info["running_mean"] = module.running_mean.detach().cpu().float().tolist()
            if module.running_var is not None:
                info["running_var"] = module.running_var.detach().cpu().float().tolist()

        return info

    elif isinstance(module, (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)):
        info["type"] = "InstanceNorm"
        info["num_features"] = module.num_features
        info["eps"] = float(module.eps)
        info["affine"] = module.affine

        if module.weight is not None:
            info["gamma"] = module.weight.detach().cpu().float().tolist()
        if module.bias is not None:
            info["beta"] = module.bias.detach().cpu().float().tolist()

        return info

    elif isinstance(module, nn.GroupNorm):
        info["type"] = "GroupNorm"
        info["num_groups"] = module.num_groups
        info["num_channels"] = module.num_channels
        info["eps"] = float(module.eps)
        info["affine"] = module.affine

        if module.weight is not None:
            info["gamma"] = module.weight.detach().cpu().float().tolist()
        if module.bias is not None:
            info["beta"] = module.bias.detach().cpu().float().tolist()

        return info

    return None


def get_pool_info(module) -> Optional[Dict[str, Any]]:
    """获取池化层的详细信息"""
    if isinstance(module, nn.MaxPool2d):
        kernel_size = module.kernel_size
        stride = module.stride if module.stride is not None else kernel_size
        padding = module.padding

        # 确保是tuple格式
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)

        return {
            "type": "MaxPool",
            "kernel_shape": list(kernel_size),
            "strides": list(stride),
            "pads": [padding[0], padding[1], padding[0], padding[1]],  # [top, left, bottom, right]
            "ceil_mode": module.ceil_mode,
            "dilation": list(
                module.dilation if isinstance(module.dilation, tuple) else (module.dilation, module.dilation))
        }

    elif isinstance(module, nn.AvgPool2d):
        kernel_size = module.kernel_size
        stride = module.stride if module.stride is not None else kernel_size
        padding = module.padding

        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(padding, int):
            padding = (padding, padding)

        return {
            "type": "AvgPool",
            "kernel_shape": list(kernel_size),
            "strides": list(stride),
            "pads": [padding[0], padding[1], padding[0], padding[1]],
            "count_include_pad": module.count_include_pad,
            "ceil_mode": module.ceil_mode
        }

    elif isinstance(module, nn.AdaptiveAvgPool2d):
        output_size = module.output_size
        if isinstance(output_size, int):
            output_size = (output_size, output_size)

        return {
            "type": "GlobalAveragePool",
            "output_size": list(output_size)
        }

    return None


def get_conv_info(module) -> Optional[Dict[str, Any]]:
    """获取卷积层的详细信息"""
    if isinstance(module, (nn.Conv2d, nn.Conv3d)):
        return {
            "type": "Conv",
            "in_channels": module.in_channels,
            "out_channels": module.out_channels,
            "kernel_size": list(module.kernel_size),
            "stride": list(module.stride),
            "padding": list(module.padding),
            "dilation": list(module.dilation),
            "groups": module.groups,
            "bias": module.bias is not None
        }
    return None


def get_activation_info(module) -> Optional[Dict[str, Any]]:
    """获取激活函数的详细信息"""
    if isinstance(module, nn.ReLU):
        return {"type": "Relu", "inplace": module.inplace}
    elif isinstance(module, nn.ReLU6):
        return {"type": "Clip", "min": 0.0, "max": 6.0}
    elif isinstance(module, nn.Hardtanh):
        return {"type": "Clip", "min": float(module.min_val), "max": float(module.max_val)}
    elif isinstance(module, nn.LeakyReLU):
        return {"type": "LeakyRelu", "alpha": float(module.negative_slope)}
    elif isinstance(module, nn.Sigmoid):
        return {"type": "Sigmoid"}
    elif isinstance(module, nn.Tanh):
        return {"type": "Tanh"}
    elif isinstance(module, nn.SiLU):
        return {"type": "Silu"}
    elif isinstance(module, nn.GELU):
        return {"type": "Gelu"}
    return None


def get_reshape_info(module) -> Optional[Dict[str, Any]]:
    """获取张量重排层的信息"""
    if isinstance(module, nn.Flatten):
        return {
            "type": "Flatten",
            "start_dim": module.start_dim,
            "end_dim": module.end_dim
        }
    return None


def get_element_wise_info(module) -> Optional[Dict[str, Any]]:
    """获取元素级操作的信息"""
    # 这些通常需要在forward过程中动态捕获
    # 预留接口给自定义层
    return None


# ==================== 自定义层信息提取 ====================

OP_TYPE_ALIASES = {
    "Conv2d": "Conv",
    "Conv3d": "Conv",
    "Conv": "Conv",
    "Linear": "Gemm",
    "BatchNorm": "BatchNormalization",
    "BatchNorm1d": "BatchNormalization",
    "BatchNorm2d": "BatchNormalization",
    "BatchNorm3d": "BatchNormalization",
    "InstanceNorm": "InstanceNormalization",
    "InstanceNorm1d": "InstanceNormalization",
    "InstanceNorm2d": "InstanceNormalization",
    "InstanceNorm3d": "InstanceNormalization",
    "GroupNorm": "InstanceNormalization",
    "LayerNorm": "LayerNormalization",
    "ReLU": "Relu",
    "ReLU6": "Relu",
    "LeakyRelu": "LeakyRelu",
    "LeakyReLU": "LeakyRelu",
    "Sigmoid": "Sigmoid",
    "Tanh": "Tanh",
    "SiLU": "Silu",
    "GELU": "Gelu",
    "Flatten": "Flatten",
    "Pad": "Pad",
    "ZeroPad2d": "Pad",
    "ConstantPad2d": "Pad",
    "MaxPool2d": "MaxPool",
    "AvgPool2d": "AveragePool",
    "AdaptiveAvgPool2d": "GlobalAveragePool",
    "Dropout": "Dropout",
    "ConcatLayer": "Concat",
    "ChannelSplitTake": "Split",
    "ChannelShuffleLayer": "Reshape",
    "Softmax": "Softmax",
    "LogSoftmax": "LogSoftmax",
    "Dropout": "Dropout",
    "ReduceMean": "ReduceMean",
    "ReduceSum": "ReduceSum",
    "ReduceStd": "ReduceStd",
    "ReduceVar": "ReduceVar",
    "Exp": "Exp",
    "Log": "Log",
    "LpNormalization": "LpNormalization",
    "LogSigmoid": "LogSigmoid",
    "LayerNormalization": "LayerNormalization",
    "GroupNormalization": "GroupNormalization",
}

_STAGE_BLOCK_RE = re.compile(r"^(stage\d+)\.(\d+)(.*)$")
_STAGE_BLOCK_SLASH_RE = re.compile(r"^(stage\d+)/(\d+)(.*)$")

FUNCTIONAL_OP_TARGETS: Dict[Any, Tuple[str, Callable[[tuple, dict, Any], Dict[str, Any]]]] = {}
METHOD_OP_TARGETS: Dict[str, Tuple[str, Callable[[tuple, dict, Any], Dict[str, Any]]]] = {}


def _aten_target(path: str):
    target = torch.ops
    for part in path.split("."):
        if not hasattr(target, part):
            return None
        target = getattr(target, part)
    return target


def _register_functional(targets, layer_type: str, attr_builder: Optional[Callable[[tuple, dict, Any], Dict[str, Any]]] = None):
    def _default_attr_builder(args, kwargs, result):
        return {}

    builder = attr_builder or _default_attr_builder
    for tgt in targets:
        if tgt is None:
            continue
        FUNCTIONAL_OP_TARGETS[tgt] = (layer_type, builder)


def _register_method(names, layer_type: str, attr_builder: Optional[Callable[[tuple, dict, Any], Dict[str, Any]]] = None):
    def _default_attr_builder(args, kwargs, result):
        return {}

    builder = attr_builder or _default_attr_builder
    for name in names:
        if name is None:
            continue
        METHOD_OP_TARGETS[name] = (layer_type, builder)


def _axis_from_args(args, kwargs, default=0):
    if "dim" in kwargs:
        return int(kwargs["dim"])
    if "axis" in kwargs:
        return int(kwargs["axis"])
    if len(args) > 1 and isinstance(args[1], (int, torch.Tensor)):
        return int(args[1])
    return default


def _shape_from_args(args, kwargs):
    if "shape" in kwargs:
        return list(kwargs["shape"])
    if len(args) > 1:
        if isinstance(args[1], (list, tuple)):
            return [int(x) for x in args[1]]
    return []


def _flatten_attr_builder(args, kwargs, result):
    start = int(kwargs.get("start_dim", args[1] if len(args) > 1 else 0))
    end = kwargs.get("end_dim", args[2] if len(args) > 2 else -1)
    end = int(end)
    return {"start_dim": start, "end_dim": end}


def _transpose_attr_builder(args, kwargs, result):
    if len(args) >= 3:
        dim0 = int(args[1])
        dim1 = int(args[2])
        return {"perm": [dim0, dim1]}
    if "dims" in kwargs:
        dims = kwargs["dims"]
        return {"perm": [int(d) for d in dims]}
    if len(args) >= 2 and isinstance(args[1], (list, tuple)):
        return {"perm": [int(d) for d in args[1]]}
    return {}


def _permute_attr_builder(args, kwargs, result):
    dims = kwargs.get("dims", args[1] if len(args) > 1 else [])
    return {"perm": [int(d) for d in dims]}


def _concat_attr_builder(args, kwargs, result):
    axis = _axis_from_args(args, kwargs, default=0)
    return {"axis": axis}


def _split_attr_builder(args, kwargs, result):
    sections = kwargs.get("split_size_or_sections", None)
    if sections is None and len(args) > 1:
        sections = args[1]
    dim = _axis_from_args(args, kwargs, default=0)
    if isinstance(sections, (list, tuple)):
        sections_list = [int(s) for s in sections]
    else:
        sections_list = [int(sections)] if sections is not None else []
    return {"axis": dim, "sections": sections_list}


def _reshape_attr_builder(args, kwargs, result):
    shape = _shape_from_args(args, kwargs)
    if shape:
        return {"shape": shape}
    if isinstance(result, torch.Tensor):
        return {"shape": list(result.shape)}
    return {}


def _unsqueeze_attr_builder(args, kwargs, result):
    dim = kwargs.get("dim", None)
    if dim is None and len(args) > 1:
        dim = args[1]
    if isinstance(dim, torch.Tensor):
        dim = int(dim.item())
    return {"axes": [int(dim)] if dim is not None else None}


def _squeeze_attr_builder(args, kwargs, result):
    dim = kwargs.get("dim", None)
    if dim is None and len(args) > 1:
        dim = args[1]
    if dim is None:
        return {}
    if isinstance(dim, (list, tuple)):
        axes = [int(d) for d in dim]
    elif isinstance(dim, torch.Tensor):
        axes = [int(dim.item())]
    else:
        axes = [int(dim)]
    return {"axes": axes}


def _pad_attr_builder(args, kwargs, result):
    pad = kwargs.get("pad", None)
    if pad is None and len(args) > 1:
        pad = args[1]
    value = kwargs.get("value", None)
    if value is None and len(args) > 2:
        value = args[2]
    mode = kwargs.get("mode", "constant")

    def _flatten_pad(p):
        if p is None:
            return []
        if isinstance(p, torch.Tensor):
            p = p.tolist()
        if isinstance(p, (list, tuple)):
            return [int(x) for x in p]
        return [int(p)]

    pads = _flatten_pad(pad)
    try:
        value_f = float(value) if value is not None else 0.0
    except (TypeError, ValueError):
        value_f = 0.0

    return {"pads": pads, "mode": str(mode), "value": value_f}


def _slice_attr_builder(args, kwargs, result):
    idx = None
    if len(args) > 1:
        idx = args[1]
    elif "index" in kwargs:
        idx = kwargs["index"]

    def _serialize(item):
        if item is None:
            return None
        if isinstance(item, torch.Tensor) and item.numel() == 1:
            return int(item.item())
        if isinstance(item, slice):
            return {"start": item.start, "stop": item.stop, "step": item.step}
        if isinstance(item, (list, tuple)):
            return [_serialize(v) for v in item]
        try:
            return int(item)
        except (TypeError, ValueError):
            return str(item)

    axis = kwargs.get("dim") or kwargs.get("axis")
    if isinstance(axis, torch.Tensor):
        axis = int(axis.item())
    elif axis is not None:
        axis = int(axis)
    return {"index": _serialize(idx), "axis": axis}


def _size_attr_builder(args, kwargs, result):
    dim = kwargs.get("dim", None)
    if dim is None and len(args) > 1:
        dim = args[1]
    if isinstance(dim, torch.Tensor):
        dim = int(dim.item())
    elif dim is not None:
        dim = int(dim)
    size_value = None
    if isinstance(result, torch.Size):
        size_value = list(result)
    elif isinstance(result, torch.Tensor):
        size_value = result.tolist()
    elif isinstance(result, (list, tuple)):
        size_value = list(result)
    elif isinstance(result, (int, float)):
        size_value = [result]
    attrs = {"dim": dim}
    if size_value is not None:
        attrs["size"] = size_value
    return attrs


def _coerce_scalar(value, default=None):
    if isinstance(value, torch.Tensor):
        value = value.item()
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _add_attr_builder(args, kwargs, result):
    alpha = kwargs.get("alpha", None)
    if alpha is None and len(args) > 2:
        alpha = args[2]
    alpha = _coerce_scalar(alpha, 1.0)
    return {"alpha": alpha}


def _sub_attr_builder(args, kwargs, result):
    alpha = kwargs.get("alpha", None)
    if alpha is None and len(args) > 2:
        alpha = args[2]
    alpha = _coerce_scalar(alpha, 1.0)
    return {"alpha": alpha}


def _div_attr_builder(args, kwargs, result):
    rounding = kwargs.get("rounding_mode", None)
    if rounding is None and len(args) > 2:
        rounding = args[2]
    rounding = str(rounding) if rounding is not None else None
    return {"rounding_mode": rounding}


_register_functional(
    targets=(
        torch.add,
        operator.add,
        operator.iadd,
        _aten_target("aten.add.Tensor"),
        _aten_target("aten.add.Scalar"),
        _aten_target("aten.add"),
        _aten_target("aten.rsub.Scalar"),
    ),
    layer_type="Add",
    attr_builder=_add_attr_builder
)
_register_functional(
    targets=(
        torch.sub,
        operator.sub,
        operator.isub,
        _aten_target("aten.sub.Tensor"),
        _aten_target("aten.sub.Scalar"),
        _aten_target("aten.rsub.Tensor"),
    ),
    layer_type="Sub",
    attr_builder=_sub_attr_builder
)
_register_functional(
    targets=(
        torch.mul,
        operator.mul,
        operator.imul,
        _aten_target("aten.mul.Tensor"),
        _aten_target("aten.mul.Scalar"),
    ),
    layer_type="Mul"
)
_register_functional(
    targets=(
        torch.div,
        operator.truediv,
        operator.itruediv,
        _aten_target("aten.div.Tensor"),
        _aten_target("aten.div.Scalar"),
        _aten_target("aten.true_divide.default"),
    ),
    layer_type="Div",
    attr_builder=_div_attr_builder
)
_register_functional(
    targets=(torch.cat, getattr(torch, "concat", None), _aten_target("aten.cat.default")),
    layer_type="Concat",
    attr_builder=_concat_attr_builder
)
_register_functional(
    targets=(
        torch.reshape,
        getattr(torch.Tensor, "reshape", None),
        _aten_target("aten.reshape.default"),
        _aten_target("aten.reshape.Scalar"),
        _aten_target("aten.view.default"),
    ),
    layer_type="Reshape",
    attr_builder=_reshape_attr_builder
)
_register_functional(
    targets=(torch.flatten, _aten_target("aten.flatten.using_ints")),
    layer_type="Flatten",
    attr_builder=_flatten_attr_builder
)
_register_functional(
    targets=(getattr(torch, "unsqueeze", None), getattr(torch.Tensor, "unsqueeze", None), _aten_target("aten.unsqueeze.default")),
    layer_type="Unsqueeze",
    attr_builder=_unsqueeze_attr_builder
)
_register_functional(
    targets=(getattr(torch, "squeeze", None), getattr(torch.Tensor, "squeeze", None), _aten_target("aten.squeeze.default")),
    layer_type="Squeeze",
    attr_builder=_squeeze_attr_builder
)
_register_functional(
    targets=(torch.transpose, _aten_target("aten.transpose.int")),
    layer_type="Transpose",
    attr_builder=_transpose_attr_builder
)
_register_functional(
    targets=(torch.permute, _aten_target("aten.permute.default")),
    layer_type="Transpose",
    attr_builder=_permute_attr_builder
)
_register_functional(
    targets=(torch.split, _aten_target("aten.split.Tensor"), _aten_target("aten.split_with_sizes.default")),
    layer_type="Split",
    attr_builder=_split_attr_builder
)
_register_functional(
    targets=(torch.chunk, _aten_target("aten.chunk.default")),
    layer_type="Split",
    attr_builder=_split_attr_builder
)
_register_functional(
    targets=(
        _aten_target("aten._reshape_alias"),
        _aten_target("aten.alias"),
    ),
    layer_type="Reshape",
    attr_builder=_reshape_attr_builder
)
_register_functional(
    targets=(getattr(torch.nn.functional, "pad", None), getattr(torch, "pad", None), _aten_target("aten.constant_pad_nd")),
    layer_type="Pad",
    attr_builder=_pad_attr_builder
)

def _minmax_attr_builder(args, kwargs, result):
    if len(args) >= 2 and isinstance(args[1], torch.Tensor):
        return {"mode": "elementwise"}
    value = kwargs.get("other", None)
    if value is None and len(args) >= 2:
        value = args[1]
    if isinstance(value, torch.Tensor):
        return {"mode": "elementwise"}
    return {"limit": float(value) if value is not None else None}


def _clamp_attr_builder(args, kwargs, result):
    min_val = kwargs.get("min", None)
    max_val = kwargs.get("max", None)
    if len(args) > 1 and min_val is None:
        min_val = args[1]
    if len(args) > 2 and max_val is None:
        max_val = args[2]
    def _to_float(v):
        if isinstance(v, torch.Tensor):
            return float(v.item())
        if v is None:
            return None
        return float(v)
    return {"min": _to_float(min_val), "max": _to_float(max_val)}


def _where_attr_builder(args, kwargs, result):
    return {"broadcast": True}


def _power_attr_builder(args, kwargs, result):
    exponent = kwargs.get("exponent", None)
    if exponent is None and len(args) > 1:
        exponent = args[1]
    if isinstance(exponent, torch.Tensor):
        attrs = {"exponent_tensor": True}
    else:
        attrs = {"exponent": float(exponent) if exponent is not None else None}
    return attrs


def _leaky_relu_attr_builder(args, kwargs, result):
    slope = kwargs.get("negative_slope", None)
    if slope is None and len(args) > 1:
        slope = args[1]
    try:
        alpha = float(slope) if slope is not None else 0.01
    except (TypeError, ValueError):
        alpha = 0.01
    return {"alpha": alpha}


def _relu6_attr_builder(args, kwargs, result):
    return {"min": 0.0, "max": 6.0}


def _dropout_attr_builder(args, kwargs, result):
    p = kwargs.get("p", None)
    if p is None and len(args) > 1:
        p = args[1]
    try:
        ratio = float(p) if p is not None else 0.5
    except (TypeError, ValueError):
        ratio = 0.5
    training = kwargs.get("training", None)
    if training is None and len(args) > 2:
        training = args[2]
    training = bool(training)
    return {"ratio": ratio, "training": training}


def _dropout_attr_builder_factory(mode: str):
    def builder(args, kwargs, result):
        attrs = _dropout_attr_builder(args, kwargs, result)
        attrs["mode"] = mode
        return attrs
    return builder


def _softmax_attr_builder(args, kwargs, result):
    dim = kwargs.get("dim", kwargs.get("axis", None))
    if dim is None and len(args) > 1:
        dim = args[1]
    dim = int(dim) if dim is not None else -1
    half_to_float = bool(kwargs.get("half_to_float", False))
    return {"axis": dim, "half_to_float": half_to_float}


def _reduction_attr_builder(op_name: str):
    def builder(args, kwargs, result):
        dim = kwargs.get("dim", None)
        if dim is None and len(args) > 1:
            dim = args[1]
        if dim is None:
            axes = None
        elif isinstance(dim, (list, tuple)):
            axes = [int(d) for d in dim]
        else:
            axes = [int(dim)]
        keepdim = bool(kwargs.get("keepdim", False))
        dtype = kwargs.get("dtype", None)
        attrs = {"axes": axes, "keepdim": keepdim, "op": op_name}
        if dtype is not None:
            attrs["dtype"] = str(dtype)
        return attrs
    return builder


def _norm_attr_builder(args, kwargs, result):
    p = kwargs.get("p", None)
    if p is None and len(args) > 1:
        p = args[1]
    dim = kwargs.get("dim", None)
    if dim is None and len(args) > 2:
        dim = args[2]
    if dim is None:
        axes = None
    elif isinstance(dim, (list, tuple)):
        axes = [int(d) for d in dim]
    else:
        axes = [int(dim)]
    keepdim = bool(kwargs.get("keepdim", False))
    attrs = {
        "p": float(p) if p is not None else 2.0,
        "axes": axes,
        "keepdim": keepdim,
    }
    return attrs


def _normalize_attr_builder(args, kwargs, result):
    p = kwargs.get("p", None)
    dim = kwargs.get("dim", None)
    eps = kwargs.get("eps", None)
    if p is None and len(args) > 1:
        p = args[1]
    if dim is None and len(args) > 2:
        dim = args[2]
    if eps is None and len(args) > 3:
        eps = args[3]
    if dim is None:
        axes = None
    elif isinstance(dim, (list, tuple)):
        axes = [int(d) for d in dim]
    else:
        axes = [int(dim)]
    attrs = {
        "p": float(p) if p is not None else 2.0,
        "axes": axes,
        "eps": float(eps) if eps is not None else 1e-12,
    }
    return attrs


def _moment_attr_builder(op_name: str, returns_mean: bool = False):
    def builder(args, kwargs, result):
        dim = kwargs.get("dim", None)
        if dim is None and len(args) > 1:
            dim = args[1]
        if isinstance(dim, (list, tuple)):
            axes = [int(d) for d in dim]
        elif dim is None:
            axes = None
        else:
            axes = [int(dim)]
        unbiased = kwargs.get("unbiased", None)
        if unbiased is None and len(args) > 2:
            candidate = args[2]
            if isinstance(candidate, bool):
                unbiased = candidate
        if unbiased is None:
            unbiased = True
        keepdim = kwargs.get("keepdim", False)
        if isinstance(keepdim, torch.Tensor):
            keepdim = bool(keepdim.item())
        attrs = {"axes": axes, "keepdim": bool(keepdim), "unbiased": bool(unbiased), "op": op_name}
        if returns_mean:
            attrs["returns_mean"] = True
        return attrs
    return builder


def _unary_attr_builder(op_name: str):
    def builder(args, kwargs, result):
        return {"op": op_name}
    return builder


def _batch_norm_attr_builder(args, kwargs, result):
    eps = kwargs.get("eps", None)
    momentum = kwargs.get("momentum", None)
    training = kwargs.get("training", None)
    weight = kwargs.get("weight", None)
    bias = kwargs.get("bias", None)
    if eps is None and len(args) > 7:
        eps = args[7]
    if momentum is None and len(args) > 6:
        momentum = args[6]
    if training is None and len(args) > 5:
        training = args[5]
    if weight is None and len(args) > 3:
        weight = args[3]
    if bias is None and len(args) > 4:
        bias = args[4]

    def _to_float(val, default):
        if isinstance(val, torch.Tensor):
            return float(val.item())
        if val is None:
            return default
        return float(val)

    def _to_bool(val, default):
        if isinstance(val, torch.Tensor):
            return bool(val.item())
        if val is None:
            return default
        return bool(val)

    attrs = {
        "eps": _to_float(eps, 1e-5),
        "momentum": _to_float(momentum, 0.1),
        "training": _to_bool(training, False),
        "affine": bool(weight is not None or bias is not None),
    }
    return attrs


def _instance_norm_attr_builder(args, kwargs, result):
    eps = kwargs.get("eps", None)
    momentum = kwargs.get("momentum", None)
    use_input_stats = kwargs.get("use_input_stats", None)
    running_mean = kwargs.get("running_mean", None)
    running_var = kwargs.get("running_var", None)
    weight = kwargs.get("weight", None)
    bias = kwargs.get("bias", None)
    if running_mean is None and len(args) > 1:
        running_mean = args[1]
    if running_var is None and len(args) > 2:
        running_var = args[2]
    if weight is None and len(args) > 3:
        weight = args[3]
    if bias is None and len(args) > 4:
        bias = args[4]
    if use_input_stats is None and len(args) > 5:
        use_input_stats = args[5]
    if momentum is None and len(args) > 6:
        momentum = args[6]
    if eps is None and len(args) > 7:
        eps = args[7]

    def _to_float(val, default):
        if isinstance(val, torch.Tensor):
            return float(val.item())
        if val is None:
            return default
        return float(val)

    def _to_bool(val, default):
        if isinstance(val, torch.Tensor):
            return bool(val.item())
        if val is None:
            return default
        return bool(val)

    def _maybe_flat_list(val):
        data = _tensor_to_flat_list(val)
        return data if data is not None else None

    epsilon_val = _to_float(eps, 1e-5)
    attrs = {
        "eps": epsilon_val,
        "epsilon": epsilon_val,
        "momentum": _to_float(momentum, 0.1),
        "use_input_stats": _to_bool(use_input_stats, True),
        "affine": bool(weight is not None or bias is not None),
    }
    for key, tensor in (
        ("running_mean", running_mean),
        ("running_var", running_var),
        ("gamma", weight),
        ("beta", bias),
    ):
        flat = _maybe_flat_list(tensor)
        if flat is not None:
            attrs[key] = flat
    return attrs


def _layer_norm_attr_builder(args, kwargs, result):
    normalized_shape = kwargs.get("normalized_shape", None)
    if normalized_shape is None and len(args) > 1:
        normalized_shape = args[1]
    shape_list: List[int] = []
    if isinstance(normalized_shape, torch.Size):
        shape_list = list(int(s) for s in normalized_shape)
    elif isinstance(normalized_shape, (list, tuple)):
        shape_list = [int(s) for s in normalized_shape]
    elif normalized_shape is not None:
        shape_list = [int(normalized_shape)]
    eps = kwargs.get("eps", None)
    if eps is None and len(args) > 2:
        eps = args[2]
    elementwise_affine = kwargs.get("elementwise_affine", True)
    attrs = {
        "normalized_shape": shape_list,
        "eps": float(eps) if eps is not None else 1e-5,
        "elementwise_affine": bool(elementwise_affine),
    }
    return attrs


def _group_norm_attr_builder(args, kwargs, result):
    num_groups = kwargs.get("num_groups", None)
    if num_groups is None and len(args) > 1:
        num_groups = args[1]
    eps = kwargs.get("eps", None)
    if eps is None and len(args) > 4:
        eps = args[4]
    weight = kwargs.get("weight", None)
    bias = kwargs.get("bias", None)
    attrs = {
        "num_groups": int(num_groups) if num_groups is not None else None,
        "eps": float(eps) if eps is not None else 1e-5,
        "affine": bool(weight is not None or bias is not None),
    }
    return attrs


def _gelu_attr_builder(args, kwargs, result):
    approx = kwargs.get("approximate", None)
    if approx is None and len(args) > 1:
        approx = args[1]
    if isinstance(approx, torch.Tensor):
        approx = approx.item()
    return {"approximate": str(approx) if approx is not None else "none"}


_register_method(("view", "reshape", "reshape_"), "Reshape", _reshape_attr_builder)
_register_method(("flatten", "flatten_"), "Flatten", _flatten_attr_builder)
_register_method(("transpose", "transpose_"), "Transpose", _transpose_attr_builder)
_register_method(("permute",), "Transpose", _permute_attr_builder)
_register_method(("split", "split_", "split_with_sizes"), "Split", _split_attr_builder)
_register_method(("chunk",), "Split", _split_attr_builder)
_register_method(("unsqueeze", "unsqueeze_"), "Unsqueeze", _unsqueeze_attr_builder)
_register_method(("squeeze", "squeeze_"), "Squeeze", _squeeze_attr_builder)
_register_method(("expand",), "Reshape", _reshape_attr_builder)
_register_method(("contiguous",), "Reshape", lambda args, kwargs, result: {"contiguous": True})
_register_method(("size",), "Shape", _size_attr_builder)
_register_method(("relu_", "relu"), "Relu", lambda args, kwargs, result: {})
_register_method(("relu6", "relu6_"), "Clip", _relu6_attr_builder)
_register_method(("clamp_", "clamp"), "Clip", _clamp_attr_builder)
_register_method(("add", "add_"), "Add", _add_attr_builder)
_register_method(("sub", "sub_"), "Sub", _sub_attr_builder)
_register_method(("mul", "mul_"), "Mul", lambda args, kwargs, result: {})
_register_method(("div", "div_", "divide", "divide_"), "Div", _div_attr_builder)
_register_method(("matmul",), "MatMul", lambda args, kwargs, result: {})
_register_method(("bmm",), "MatMul", lambda args, kwargs, result: {})
_register_method(("leaky_relu_", "leaky_relu"), "LeakyRelu", _leaky_relu_attr_builder)
_register_method(("sigmoid_", "sigmoid"), "Sigmoid", lambda args, kwargs, result: {})
_register_method(("tanh_", "tanh"), "Tanh", lambda args, kwargs, result: {})
_register_method(("silu_", "silu"), "Silu", lambda args, kwargs, result: {})
_register_method(("gelu_", "gelu"), "Gelu", lambda args, kwargs, result: {})
_register_method(("softmax",), "Softmax", _softmax_attr_builder)
_register_method(("log_softmax",), "LogSoftmax", _softmax_attr_builder)
_register_method(("dropout", "dropout_"), "Dropout", _dropout_attr_builder)
_register_method(("dropout2d", "dropout2d_"), "Dropout", _dropout_attr_builder_factory("dropout2d"))
_register_method(("dropout3d", "dropout3d_"), "Dropout", _dropout_attr_builder_factory("dropout3d"))
_register_method(("alpha_dropout", "alpha_dropout_"), "Dropout", _dropout_attr_builder_factory("alpha_dropout"))
_register_method(("feature_alpha_dropout", "feature_alpha_dropout_"), "Dropout", _dropout_attr_builder_factory("feature_alpha_dropout"))
_register_method(("logsigmoid", "logsigmoid_"), "LogSigmoid", _unary_attr_builder("logsigmoid"))
_register_method(("mean",), "ReduceMean", _reduction_attr_builder("mean"))
_register_method(("sum",), "ReduceSum", _reduction_attr_builder("sum"))
_register_method(("exp_", "exp"), "Exp", _unary_attr_builder("exp"))
_register_method(("log_", "log"), "Log", _unary_attr_builder("log"))
_register_method(("norm",), "LpNormalization", _norm_attr_builder)
_register_method(("std",), "ReduceStd", _moment_attr_builder("std"))
_register_method(("var",), "ReduceVar", _moment_attr_builder("var"))
_register_method(("normalize",), "LpNormalization", _normalize_attr_builder)


relu_func_targets = [
    getattr(torch, "relu", None),
    _fn("relu"),
    getattr(torch, "relu_", None),
    _aten_target("aten.relu.default"),
    _aten_target("aten.relu_"),
    _aten_target("aten.relu.out"),
]
_register_functional(
    targets=relu_func_targets,
    layer_type="Relu"
)
clamp_targets = [
    getattr(torch, "clamp", None),
    _fn("hardtanh"),  # clamp alias
    getattr(torch.Tensor, "clamp_", None),
    _aten_target("aten.clamp.default"),
    _aten_target("aten.clamp.Tensor"),
    _aten_target("aten.clamp.out"),
    _aten_target("aten.clamp_min.Tensor"),
    _aten_target("aten.clamp_max.Tensor"),
]
_register_functional(
    targets=clamp_targets,
    layer_type="Clip",
    attr_builder=_clamp_attr_builder
)
_register_functional(
    targets=(
        _fn("relu6"),
    ),
    layer_type="Clip",
    attr_builder=_relu6_attr_builder
)
minmax_targets = [
    getattr(torch, "minimum", None),
    getattr(torch, "maximum", None),
    _aten_target("aten.minimum"),
    _aten_target("aten.maximum"),
    getattr(torch, "min", None),
    getattr(torch, "max", None),
    _aten_target("aten.min.Tensor"),
    _aten_target("aten.max.Tensor"),
    _aten_target("aten.min.out"),
    _aten_target("aten.max.out"),
]
_register_functional(
    targets=minmax_targets,
    layer_type="ElementwiseMinMax",
    attr_builder=_minmax_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "where", None),
        _aten_target("aten.where.self"),
        _aten_target("aten.where.scalar"),
    ),
    layer_type="Where",
    attr_builder=_where_attr_builder
)
_register_functional(
    targets=(
        torch.pow,
        _aten_target("aten.pow.Tensor_Scalar"),
        _aten_target("aten.pow.Tensor_Tensor"),
        _aten_target("aten.pow.Scalar"),
    ),
    layer_type="Pow",
    attr_builder=_power_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "leaky_relu", None),
        _fn("leaky_relu"),
        getattr(torch.Tensor, "leaky_relu_", None),
        _aten_target("aten.leaky_relu"),
        _aten_target("aten.leaky_relu_"),
    ),
    layer_type="LeakyRelu",
    attr_builder=_leaky_relu_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "sigmoid", None),
        _fn("sigmoid"),
        getattr(torch.Tensor, "sigmoid_", None),
        _aten_target("aten.sigmoid"),
        _aten_target("aten.sigmoid_"),
        _special("expit"),
    ),
    layer_type="Sigmoid"
)
_register_functional(
    targets=(
        getattr(torch, "tanh", None),
        _fn("tanh"),
        getattr(torch.Tensor, "tanh_", None),
        _aten_target("aten.tanh"),
        _aten_target("aten.tanh_"),
    ),
    layer_type="Tanh"
)
_register_functional(
    targets=(
        _fn("silu"),
        _aten_target("aten.silu"),
        _aten_target("aten.silu_"),
    ),
    layer_type="Silu"
)
_register_functional(
    targets=(
        _fn("gelu"),
        _aten_target("aten.gelu"),
    ),
    layer_type="Gelu",
    attr_builder=_gelu_attr_builder
)
_register_functional(
    targets=(
        _fn("layer_norm"),
    ),
    layer_type="LayerNormalization",
    attr_builder=_layer_norm_attr_builder
)
_register_functional(
    targets=(
        _fn("group_norm"),
    ),
    layer_type="GroupNormalization",
    attr_builder=_group_norm_attr_builder
)
_register_functional(
    targets=(
        _fn("batch_norm"),
        _aten_target("aten.batch_norm"),
    ),
    layer_type="BatchNormalization",
    attr_builder=_batch_norm_attr_builder
)
_register_functional(
    targets=(
        _fn("instance_norm"),
        _aten_target("aten.instance_norm"),
    ),
    layer_type="InstanceNormalization",
    attr_builder=_instance_norm_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "matmul", None),
        torch.mm,
        torch.bmm,
        _aten_target("aten.matmul"),
        _aten_target("aten.mm"),
        _aten_target("aten.bmm"),
    ),
    layer_type="MatMul"
)
_register_functional(
    targets=(
        getattr(torch, "softmax", None),
        _fn("softmax"),
        _aten_target("aten._softmax"),
        _aten_target("aten.softmax.int"),
    ),
    layer_type="Softmax",
    attr_builder=_softmax_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "log_softmax", None),
        _fn("log_softmax"),
        _aten_target("aten._log_softmax"),
        _aten_target("aten.log_softmax.int"),
    ),
    layer_type="LogSoftmax",
    attr_builder=_softmax_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "dropout", None),
        _fn("dropout"),
        _aten_target("aten.dropout"),
    ),
    layer_type="Dropout",
    attr_builder=_dropout_attr_builder_factory("dropout")
)
for variant in ("dropout2d", "dropout3d", "alpha_dropout", "feature_alpha_dropout"):
    targets = [
        getattr(torch, variant, None),
        _fn(variant),
        _aten_target(f"aten.{variant}"),
    ]
    mode = variant
    _register_functional(
        targets=targets,
        layer_type="Dropout",
        attr_builder=_dropout_attr_builder_factory(mode)
    )
_register_functional(
    targets=(
        getattr(torch, "mean", None),
        _fn("mean"),
        getattr(torch.Tensor, "mean", None),
        _aten_target("aten.mean"),
    ),
    layer_type="ReduceMean",
    attr_builder=_reduction_attr_builder("mean")
)
_register_functional(
    targets=(
        getattr(torch, "sum", None),
        _fn("sum"),
        getattr(torch.Tensor, "sum", None),
        _aten_target("aten.sum"),
    ),
    layer_type="ReduceSum",
    attr_builder=_reduction_attr_builder("sum")
)
_register_functional(
    targets=(
        getattr(torch, "exp", None),
        _fn("exp"),
        getattr(torch.Tensor, "exp", None),
        _aten_target("aten.exp"),
    ),
    layer_type="Exp",
    attr_builder=_unary_attr_builder("exp")
)
_register_functional(
    targets=(
        getattr(torch, "log", None),
        _fn("log"),
        getattr(torch.Tensor, "log", None),
        _aten_target("aten.log"),
    ),
    layer_type="Log",
    attr_builder=_unary_attr_builder("log")
)
_register_functional(
    targets=(
        getattr(torch, "logsigmoid", None),
        _fn("logsigmoid"),
        _aten_target("aten.log_sigmoid_forward"),
    ),
    layer_type="LogSigmoid",
    attr_builder=_unary_attr_builder("logsigmoid")
)
_register_functional(
    targets=(
        getattr(torch, "norm", None),
        getattr(torch.Tensor, "norm", None),
        _aten_target("aten.norm"),
    ),
    layer_type="LpNormalization",
    attr_builder=_norm_attr_builder
)
_register_functional(
    targets=(
        _fn("normalize"),
    ),
    layer_type="LpNormalization",
    attr_builder=_normalize_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "std", None),
        getattr(torch.Tensor, "std", None),
        _fn("std"),
        _aten_target("aten.std"),
    ),
    layer_type="ReduceStd",
    attr_builder=_moment_attr_builder("std")
)
_register_functional(
    targets=(
        getattr(torch, "var", None),
        getattr(torch.Tensor, "var", None),
        _fn("var"),
        _aten_target("aten.var"),
    ),
    layer_type="ReduceVar",
    attr_builder=_moment_attr_builder("var")
)
_register_functional(
    targets=(
        _aten_target("aten._shape_as_tensor"),
    ),
    layer_type="Shape",
    attr_builder=lambda args, kwargs, result: {"to_tensor": True}
)
_register_functional(
    targets=(
        _aten_target("aten.size"),
        _aten_target("aten.size.int"),
        _aten_target("aten.sym_size"),
        _aten_target("aten.sym_size.int"),
    ),
    layer_type="Shape",
    attr_builder=_size_attr_builder
)
_register_functional(
    targets=(
        getattr(torch, "std_mean", None),
        _fn("std_mean"),
        _aten_target("aten.std_mean"),
    ),
    layer_type="ReduceStd",
    attr_builder=_moment_attr_builder("std", returns_mean=True)
)
_register_functional(
    targets=(
        getattr(torch, "var_mean", None),
        _fn("var_mean"),
        _aten_target("aten.var_mean"),
    ),
    layer_type="ReduceVar",
    attr_builder=_moment_attr_builder("var", returns_mean=True)
)
_register_functional(
    targets=(
        getattr(torch, "std", None),
        getattr(torch.Tensor, "std", None),
        _fn("std"),
        _aten_target("aten.std"),
    ),
    layer_type="ReduceStd",
    attr_builder=_moment_attr_builder("std")
)
_register_functional(
    targets=(
        getattr(torch, "var", None),
        getattr(torch.Tensor, "var", None),
        _fn("var"),
        _aten_target("aten.var"),
    ),
    layer_type="ReduceVar",
    attr_builder=_moment_attr_builder("var")
)


def map_layer_type_to_onnx(layer_type: str) -> str:
    return OP_TYPE_ALIASES.get(layer_type, layer_type)


def normalize_layer_name(raw_name: str, layer_type: str) -> str:
    """
    将 PyTorch 模块名转换为 ONNX 风格路径（使用 / 分隔）。
    heuristic: stage2.0.branch1.0 -> /stage2/stage2.0/branch1/branch1.0/{type}
    """
    alias = map_layer_type_to_onnx(layer_type)
    path = raw_name.replace(".", "/")

    match = _STAGE_BLOCK_RE.match(raw_name)
    if not match:
        slash_match = _STAGE_BLOCK_SLASH_RE.match(path.lstrip("/"))
        if slash_match:
            match = slash_match
    if match:
        stage_prefix, block_idx, remainder = match.groups()
        remainder_path = remainder.replace(".", "/")
        if remainder_path.startswith("/"):
            remainder_path = remainder_path[1:]
        prefix_path = f"{stage_prefix}/{stage_prefix}.{block_idx}"
        if remainder_path:
            path = f"{prefix_path}/{remainder_path}"
        else:
            path = prefix_path

    if not path.startswith("/"):
        path = f"/{path}"
    return f"{path}/{alias}"


def canonicalize_onnx_name(raw_name: Optional[str]) -> str:
    """将 ONNX 节点名标准化为 /path 形式，便于与 FX 命名对齐。"""
    if not raw_name:
        return "/"
    name = raw_name.replace(".", "/")
    name = re.sub(r"/+/", "/", name)
    if not name.startswith("/"):
        name = f"/{name}"
    return name


def get_custom_layer_info(module, layer_name: str = "") -> Optional[Dict[str, Any]]:
    """提取自定义层的信息（如ConcatLayer, ChannelSplitTake等）"""
    module_type = type(module).__name__

    # ConcatLayer
    if module_type == "ConcatLayer":
        return {
            "type": "Concat",
            "dim": getattr(module, "dim", 1)
        }

    # ChannelSplitTake
    elif module_type == "ChannelSplitTake":
        return {
            "type": "Split",
            "dim": getattr(module, "dim", 1),
            "chunks": getattr(module, "chunks", 2),
            "index": getattr(module, "index", 0)
        }

    # ChannelShuffleLayer
    elif module_type == "ChannelShuffleLayer":
        return {
            "type": "ChannelShuffleLayer",
            "groups": getattr(module, "groups", 1)
        }

    return None


# ==================== 统一接口 ====================

def extract_layer_metadata(name: str, module: nn.Module) -> Dict[str, Any]:
    """
    提取单层的元数据 (layer_type, attributes, weights)
    """
    metadata: Dict[str, Any] = {
        "name": name,
        "layer_type": "Unknown",
        "attributes": {},
        "weights": {}
    }

    # 1. 卷积
    conv_info = get_conv_info(module)
    if conv_info:
        metadata["layer_type"] = conv_info["type"]
        metadata["attributes"] = conv_info
        if isinstance(module, (nn.Conv2d, nn.Conv3d)):
            if module.weight is not None:
                metadata["weights"]["weight"] = module.weight.detach().cpu().float().tolist()
            if module.bias is not None:
                metadata["weights"]["bias"] = module.bias.detach().cpu().float().tolist()
        return metadata

    # 2. Linear
    if isinstance(module, nn.Linear):
        metadata["layer_type"] = "Gemm"
        metadata["attributes"] = {
            "in_features": module.in_features,
            "out_features": module.out_features,
            "bias": module.bias is not None
        }
        if module.weight is not None:
            metadata["weights"]["weight"] = module.weight.detach().cpu().float().tolist()
        if module.bias is not None:
            metadata["weights"]["bias"] = module.bias.detach().cpu().float().tolist()
        return metadata

    # 3. Normalization
    norm_info = get_norm_info(module, running_stats=True)
    if norm_info:
        metadata["layer_type"] = norm_info.pop("type")
        # 分离attributes和weights
        attrs = {}
        weights = {}
        for k, v in norm_info.items():
            if k in ["gamma", "beta", "running_mean", "running_var"]:
                weights[k] = v
            else:
                attrs[k] = v
        metadata["attributes"] = attrs
        metadata["weights"] = weights
        return metadata

    # 4. 激活
    act_info = get_activation_info(module)
    if act_info:
        metadata["layer_type"] = act_info.pop("type")
        metadata["attributes"] = act_info
        return metadata

    # 5. 池化
    pool_info = get_pool_info(module)
    if pool_info:
        metadata["layer_type"] = pool_info.pop("type")
        metadata["attributes"] = pool_info
        return metadata

    # 6. Reshape
    reshape_info = get_reshape_info(module)
    if reshape_info:
        metadata["layer_type"] = reshape_info.pop("type")
        metadata["attributes"] = reshape_info
        return metadata

    # 7. Padding
    pad_info = get_padding_info(module)
    if pad_info:
        metadata["layer_type"] = "Pad"
        metadata["attributes"] = pad_info
        return metadata

    # 8. 自定义层
    custom_info = get_custom_layer_info(module, name)
    if custom_info:
        metadata["layer_type"] = custom_info.pop("type")
        metadata["attributes"] = custom_info
        return metadata

    # 默认：未知
    metadata["layer_type"] = type(module).__name__
    return metadata


def export_complete_layer_info(
        model: nn.Module,
        output_path: str,
        include_weights: bool = True,
        verbose: bool = True,
        logger=None
) -> List[Dict[str, Any]]:
    """
    导出完整模型层信息（包括参数和权重）
    Returns: List of layer metadata
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    layers_info = []

    for name, module in model.named_modules():
        # 跳过容器模块
        if len(list(module.children())) > 0:
            continue

        metadata = extract_layer_metadata(name, module)
        if not include_weights:
            metadata.pop("weights", None)

        layers_info.append(metadata)

        if verbose:
            logger.info(f"✅ {name} ({metadata['layer_type']})")

    # 保存到文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(layers_info, f, indent=2, ensure_ascii=False)

    logger.info(f"✅ 层信息导出完成: {output_path} ({len(layers_info)}层)")
    return layers_info


def extract_onnx_node_attrs(onnx_path: str, logger=None) -> List[Dict[str, Any]]:
    """
    从ONNX文件提取所有节点的属性
    Returns: List of {type, name, attrs}
    """
    if logger is None:
        logger = logging.getLogger(__name__)

    try:
        import onnx
        model = onnx.load(onnx_path)
        nodes_info = []
        type_counters: Dict[str, int] = defaultdict(int)

        for idx, node in enumerate(model.graph.node):
            node_type = node.op_type
            node_name = node.name or f"{node_type}_{idx}"
            type_index = type_counters[node_type]
            type_counters[node_type] += 1
            canonical_name = canonicalize_onnx_name(node_name)

            node_info = {
                "type": node_type,
                "name": node_name,
                "canonical_name": canonical_name,
                "attrs": {},
                "index": idx,
                "type_index": type_index,
                "type_key": f"{node_type}#{type_index}",
            }

            # 提取属性
            for attr in node.attribute:
                attr_value = _serialize_onnx_attribute(attr)
                if attr_value is not None:
                    node_info["attrs"][attr.name] = attr_value

            nodes_info.append(node_info)

        logger.info(f"✅ 从ONNX提取了 {len(nodes_info)} 个节点")
        return nodes_info

    except ImportError:
        logger.error("未安装onnx库")
    except Exception as e:
        logger.error(f"提取ONNX节点属性失败: {e}")
    return []


def _serialize_onnx_attribute(attr):
    """将ONNX AttributeProto转换为Python对象"""
    import onnx

    if attr.type == onnx.AttributeProto.INT:
        return int(attr.i)
    elif attr.type == onnx.AttributeProto.INTS:
        return [int(v) for v in attr.ints]
    elif attr.type == onnx.AttributeProto.FLOAT:
        return float(attr.f)
    elif attr.type == onnx.AttributeProto.FLOATS:
        return [float(v) for v in attr.floats]
    elif attr.type == onnx.AttributeProto.STRING:
        return attr.s.decode("utf-8", errors="ignore")
    elif attr.type == onnx.AttributeProto.STRINGS:
        return [s.decode("utf-8", errors="ignore") for s in attr.strings]
    elif attr.type == onnx.AttributeProto.TENSOR:
        from onnx import numpy_helper
        return numpy_helper.to_array(attr.t).tolist()

    return None


# ==================== 运行时激活捕获 ====================

class LayerActivationCapture:
    """捕获模型推理时每一层的输入输出，用于生成witness"""

    def __init__(self, model: nn.Module, logger=None):
        self.model = model
        self.logger = logger or logging.getLogger(__name__)
        self.hooks = []
        self.activations = []
        self.layer_metadata = {}

    def register_hooks(self, layer_types: Optional[Tuple] = None):
        """注册forward hooks以捕获激活"""
        capture_all = layer_types is None

        for name, module in self.model.named_modules():
            is_leaf = len(list(module.children())) == 0
            if not is_leaf:
                continue

            should_capture = capture_all or isinstance(module, layer_types)
            if should_capture:
                hook = module.register_forward_hook(self._make_hook(name, module))
                self.hooks.append(hook)

        self.logger.info(f"已注册 {len(self.hooks)} 个hooks")

    def _make_hook(self, name: str, module: nn.Module):
        """创建hook函数"""

        def hook_fn(m, inp, out):
            # 提取元数据
            metadata = extract_layer_metadata(name, module)

            # 处理输入
            if isinstance(inp, (tuple, list)):
                inp_tensor = inp[0] if len(inp) > 0 and isinstance(inp[0], torch.Tensor) else None
            else:
                inp_tensor = inp if isinstance(inp, torch.Tensor) else None

            # 处理输出
            if isinstance(out, (tuple, list)):
                out_tensor = out[0] if len(out) > 0 and isinstance(out[0], torch.Tensor) else None
            else:
                out_tensor = out if isinstance(out, torch.Tensor) else None

            if inp_tensor is not None and out_tensor is not None:
                self.activations.append({
                    "name": name,
                    "metadata": metadata,
                    "input_shape": list(inp_tensor.shape),
                    "output_shape": list(out_tensor.shape),
                    "input": inp_tensor.detach().cpu(),
                    "output": out_tensor.detach().cpu()
                })

        return hook_fn

    def capture(self, input_data: torch.Tensor) -> torch.Tensor:
        """执行前向传播并捕获激活"""
        self.activations = []

        with torch.no_grad():
            output = self.model(input_data)

        self.logger.info(f"捕获了 {len(self.activations)} 层的激活")
        return output

    def remove_hooks(self):
        """移除所有hooks"""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def export_witness(
            self,
            model_input: torch.Tensor,
            model_output: torch.Tensor,
            output_path: str,
            quant_scale: int = 1024,
            onnx_nodes: Optional[List[Dict]] = None
    ):
        """
        导出完整的witness文件

        Args:
            model_input: 模型输入
            model_output: 模型输出
            output_path: 输出文件路径
            quant_scale: 量化缩放因子
            onnx_nodes: ONNX节点信息（用于补充属性）
        """
        qmin, qmax = -32768, 32767

        # 构建ONNX属性字典
        onnx_attr_map = defaultdict(deque)
        if onnx_nodes:
            for node in onnx_nodes:
                node_type = node.get("type")
                if node_type:
                    onnx_attr_map[node_type].append(node)

        # 处理每一层
        layers = []
        weight_scale = _weight_scale_from_env()
        for act in self.activations:
            # 量化输入输出
            inp_quantized = (act["input"] * quant_scale).clamp(qmin, qmax).long().flatten().tolist()
            out_quantized = (act["output"] * quant_scale).clamp(qmin, qmax).long().flatten().tolist()

            # 合并属性
            attrs = act["metadata"]["attributes"].copy()
            layer_type = act["metadata"]["layer_type"]

            # 从ONNX节点中补充属性
            if layer_type in onnx_attr_map and len(onnx_attr_map[layer_type]) > 0:
                onnx_node = onnx_attr_map[layer_type].popleft()
                onnx_attrs = onnx_node.get("attrs", {})
                # ONNX属性优先级更高
                attrs = {**attrs, **onnx_attrs}

            layer_record = {
                "name": act["name"],
                "type": layer_type,
                "input_shape": act["input_shape"],
                "output_shape": act["output_shape"],
                "input": inp_quantized,
                "output": out_quantized,
                "attrs": attrs
            }
            _apply_integer_quantization(
                layer_record,
                act.get("metadata"),
                quant_scale,
                weight_scale,
                self.logger,
            )
            layers.append(layer_record)

        # 量化模型输入输出
        model_input_q = (model_input * quant_scale).clamp(qmin, qmax).long().cpu().flatten().tolist()
        model_output_q = (model_output * quant_scale).clamp(qmin, qmax).long().cpu().flatten().tolist()

        # 构建完整witness
        witness_data = {
            "version": 2,  # 增强版本
            "scale_tag": "enhanced",
            "precision_bits": 16,
            "quant_scale": quant_scale,
            "weight_scale": weight_scale,
            "layers": layers,
            "model_input": {
                "shape": list(model_input.shape),
                "quantized": model_input_q
            },
            "model_output": {
                "shape": list(model_output.shape),
                "quantized": model_output_q
            }
        }

        # 保存
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(witness_data, f, indent=2, ensure_ascii=False)

        self.logger.info(f"✅ Witness导出完成: {output_path} ({len(layers)}层)")
        return witness_data


def _collect_tensors(obj) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []

    def _walk(item):
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif isinstance(item, (list, tuple)):
            for sub in item:
                _walk(sub)
        elif isinstance(item, dict):
            for sub in item.values():
                _walk(sub)

    _walk(obj)
    return tensors


def _coerce_scalar_tensor(value) -> Optional[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, torch.Size):
        return torch.tensor(list(value), dtype=torch.int64)
    if isinstance(value, (bool, int)):
        return torch.tensor([value], dtype=torch.int64)
    if isinstance(value, float):
        return torch.tensor([value], dtype=torch.float32)
    if isinstance(value, (list, tuple)) and value:
        if all(isinstance(v, (bool, int)) for v in value):
            return torch.tensor(list(value), dtype=torch.int64)
        if all(isinstance(v, (bool, int, float)) for v in value):
            return torch.tensor(list(value), dtype=torch.float32)
    return None


def _coerce_tensors_from(obj) -> List[torch.Tensor]:
    tensors: List[torch.Tensor] = []

    def _walk(item):
        tensor = _coerce_scalar_tensor(item)
        if tensor is not None:
            tensors.append(tensor)
            return
        if isinstance(item, (list, tuple)):
            for sub in item:
                _walk(sub)
        elif isinstance(item, dict):
            for sub in item.values():
                _walk(sub)

    _walk(obj)
    return tensors


def _tensor_to_flat_list(tensor: Optional[torch.Tensor]) -> Optional[List[float]]:
    if tensor is None:
        return None
    return tensor.detach().cpu().flatten().tolist()


def _broadcast_tensor_to(tensor: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    target_shape = tuple(reference.shape)
    if tuple(tensor.shape) == target_shape:
        return tensor
    arr = tensor.detach().cpu().numpy()
    try:
        broadcast = np.broadcast_to(arr, target_shape)
    except ValueError:
        return tensor
    return torch.from_numpy(broadcast).to(tensor.device)


def _instance_norm_stats_from_tensor(tensor: Optional[torch.Tensor], epsilon: float) -> Dict[str, List[float]]:
    stats: Dict[str, List[float]] = {}
    if tensor is None or tensor.dim() < 2:
        return stats
    data = tensor.detach().to(torch.float32).cpu()
    batch = data.shape[0]
    channels = data.shape[1]
    spatial = int(np.prod(data.shape[2:])) if data.dim() > 2 else 1
    if spatial <= 0 or channels <= 0 or batch <= 0:
        return stats
    reshaped = data.reshape(batch, channels, spatial)
    mean = reshaped.mean(dim=2)
    var = reshaped.var(dim=2, unbiased=False)
    var_eps = var + float(epsilon)
    inv_std = 1.0 / torch.sqrt(var_eps)
    if batch > 1:
        mean = mean[:1]
        var = var[:1]
        var_eps = var_eps[:1]
        inv_std = inv_std[:1]
    flat_mean = mean.reshape(-1).tolist()
    flat_var = var.reshape(-1).tolist()
    flat_var_eps = var_eps.reshape(-1).tolist()
    flat_inv = inv_std.reshape(-1).tolist()
    stats["channel_mean"] = flat_mean
    stats["channel_var"] = flat_var
    stats["channel_inv_std"] = flat_inv
    stats["channel_var_eps"] = flat_var_eps
    stats["channel_inv_var_eps"] = [1.0 / max(val, 1e-12) for val in flat_var_eps]
    # 与 Rust 解析逻辑保持一致
    stats["running_mean"] = flat_mean
    stats["running_var"] = flat_var
    return stats


def _align_layer_count(layers: List[Dict[str, Any]], target_layers: int, logger: Optional[logging.Logger]) -> List[Dict[str, Any]]:
    if target_layers <= 0 or len(layers) <= target_layers:
        return layers
    trimmed = list(layers)
    removed = 0
    for idx in range(len(trimmed) - 1, -1, -1):
        if len(trimmed) <= target_layers:
            break
        attrs = trimmed[idx].get("attrs") or {}
        name = trimmed[idx].get("name", "") or ""
        if attrs.get("onnx_only") or attrs.get("onnx_mismatch") or name.startswith("/fx/"):
            trimmed.pop(idx)
            removed += 1
    if len(trimmed) > target_layers:
        removed += len(trimmed) - target_layers
        trimmed = trimmed[:target_layers]
    if logger and removed:
        logger.warning("已移除 %s 个 FX 专属/未匹配层以对齐 ONNX 层数", removed)
    return trimmed


def _parse_onnx_index(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _reorder_layers_by_onnx_index(
    layers: List[Dict[str, Any]],
    logger: Optional[logging.Logger] = None,
) -> List[Dict[str, Any]]:
    if not layers:
        return layers
    decorated: List[Tuple[Tuple[int, int], Dict[str, Any]]] = []
    changed = False
    for idx, layer in enumerate(layers):
        attrs = layer.get("attrs") or {}
        raw_index = attrs.get("onnx_index")
        parsed = _parse_onnx_index(raw_index)
        key = (parsed if parsed is not None else idx, idx)
        decorated.append((key, layer))
    decorated.sort(key=lambda item: item[0])
    reordered = []
    for new_idx, (_, layer) in enumerate(decorated):
        reordered.append(layer)
        if layer is not layers[new_idx]:
            changed = True
    if changed and logger:
        logger.debug("已按 onnx_index 对 %s 个 witness 层重新排序以匹配 ONNX 顺序", len(layers))
    return reordered


def _get_traced_graph(model: nn.Module) -> GraphModule:
    if symbolic_trace is None or GraphModule is None:
        raise RuntimeError("torch.fx 不可用，无法捕获函数式算子。请升级到支持 FX 的 PyTorch。")
    model_cls = model.__class__
    template = _TRACED_GRAPH_CACHE.get(model_cls)
    if template is None:
        template = symbolic_trace(copy.deepcopy(model).cpu())
        template.eval()
        _TRACED_GRAPH_CACHE[model_cls] = template
    gm = copy.deepcopy(template)
    gm.load_state_dict(model.state_dict())
    gm.eval()
    return gm


def _export_witness_via_hooks(
        model: nn.Module,
        input_data: torch.Tensor,
        target_layers: int,
        witness_path,
        logger,
        quant_scale: int,
) -> Dict[str, Any]:
    capture = LayerActivationCapture(model, logger)
    capture.register_hooks()
    try:
        with torch.no_grad():
            output = capture.capture(input_data)
        layers = capture.activations
    finally:
        capture.remove_hooks()
    captured_layers = len(layers)
    qmin, qmax = -32768, 32767

    if target_layers <= 0:
        target_layers = captured_layers

    if captured_layers > target_layers:
        logger.warning("Hook捕获层数(%s) > 目标(%s)，执行裁剪", captured_layers, target_layers)
        layers = layers[:target_layers]
    elif captured_layers < target_layers:
        raise RuntimeError(
            f"Hook 捕获层数不足: {captured_layers} < {target_layers}，"
            "请启用 FX 或 ORT witness"
        )

    serialized_layers = []
    weight_scale = _weight_scale_from_env()
    for act in layers:
        inp_q = (act["input"] * quant_scale).clamp(qmin, qmax).long().flatten().tolist()
        out_q = (act["output"] * quant_scale).clamp(qmin, qmax).long().flatten().tolist()
        layer_type = map_layer_type_to_onnx(act["metadata"]["layer_type"])
        layer_record = {
            "name": act["name"],
            "type": layer_type,
            "input_shape": act["input_shape"],
            "output_shape": act["output_shape"],
            "input": inp_q,
            "output": out_q,
            "attrs": act["metadata"]["attributes"],
        }
        _apply_integer_quantization(
            layer_record,
            act.get("metadata"),
            quant_scale,
            weight_scale,
            logger,
        )
        serialized_layers.append(layer_record)

    model_input_q = (input_data * quant_scale).clamp(qmin, qmax).long().cpu().flatten().tolist()
    model_output_q = (output * quant_scale).clamp(qmin, qmax).long().cpu().flatten().tolist()

    witness_data = {
        "version": 2,
        "scale_tag": "hook_capture",
        "precision_bits": 16,
        "quant_scale": quant_scale,
        "weight_scale": weight_scale,
        "layers": serialized_layers,
        "model_input": {
            "shape": list(input_data.shape),
            "quantized": model_input_q,
        },
        "model_output": {
            "shape": list(output.shape),
            "quantized": model_output_q,
        },
    }

    witness_path = Path(witness_path)
    witness_path.parent.mkdir(parents=True, exist_ok=True)
    witness_path.write_text(json.dumps(witness_data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("✅ Hook 模式导出 Inference Witness 完成: %s (Layers=%s)", witness_path, len(serialized_layers))
    capture.remove_hooks()
    return witness_data


if Interpreter is not None:
    class _FXWitnessInterpreter(Interpreter):
        def __init__(
            self,
            module: torch.nn.Module,
            quant_scale: int,
            logger: Optional[logging.Logger],
            name_mapper: Optional[Callable[[str, str], str]] = None,
            qmin: int = -32768,
            qmax: int = 32767,
            onnx_nodes: Optional[List[Dict[str, Any]]] = None,
    ):
            super().__init__(module)
            self.quant_scale = quant_scale
            self.weight_scale = _weight_scale_from_env()
            self.qmin = qmin
            self.qmax = qmax
            self.logger = logger or logging.getLogger(__name__)
            self.records: List[Dict[str, Any]] = []
            self.name_mapper = name_mapper or normalize_layer_name
            self.fx_counter = 0
            self.attr_map: Dict[str, deque] = defaultdict(deque)
            self.name_map: Dict[str, deque] = defaultdict(deque)
            self.type_key_map: Dict[str, deque] = defaultdict(deque)
            self.global_nodes: deque = deque()
            self.placeholder_types = {"Constant", "Shape", "Reshape", "Mul", "Add"}
            self.type_counters: Dict[str, int] = defaultdict(int)
            self.placeholder_names: List[str] = []
            self.placeholder_index: Dict[str, int] = {}
            self._run_args: Tuple[Any, ...] = tuple()
            self._run_kwargs: Dict[str, Any] = {}
            for node in module.graph.nodes:
                if node.op == "placeholder":
                    idx = len(self.placeholder_names)
                    self.placeholder_names.append(node.target)
                    self.placeholder_index[node.target] = idx
            if onnx_nodes:
                for node in onnx_nodes:
                    self.global_nodes.append(node)
                    node.setdefault("_consumed", False)
                    node_type = node.get("type")
                    if node_type:
                        self.attr_map[node_type].append(node)
                    canonical_name = node.get("canonical_name") or canonicalize_onnx_name(node.get("name"))
                    node["canonical_name"] = canonical_name
                    if canonical_name:
                        self.name_map[canonical_name].append(node)
                    node_name = node.get("name")
                    if node_name and node_name != canonical_name:
                        self.name_map[node_name].append(node)
                    type_key = node.get("type_key")
                    if type_key:
                        self.type_key_map[type_key].append(node)

        def _quantize_tensor(self, tensor: torch.Tensor) -> List[int]:
            return (
                tensor.detach()
                .to(torch.float32)
                .mul(self.quant_scale)
                .clamp(self.qmin, self.qmax)
                .round()
                .to(torch.int64)
                .cpu()
                .flatten()
                .tolist()
            )

        def _emit_onnx_placeholder(self, node: Dict[str, Any]):
            if node.get("_consumed"):
                return
            node["_consumed"] = True
            attrs = dict(node.get("attrs") or {})
            attrs["onnx_only"] = True
            attrs["skipped"] = True
            if "onnx_index" not in attrs and node.get("index") is not None:
                attrs["onnx_index"] = node.get("index")
            if "onnx_name" not in attrs and node.get("name"):
                attrs["onnx_name"] = node.get("name")
            record = {
                "name": node.get("canonical_name") or node.get("name"),
                "type": node.get("type"),
                "input_shape": [],
                "output_shape": [],
                "input": [],
                "output": [],
                "attrs": attrs,
            }
            self.records.append(record)

        def _drain_onnx_placeholders(self, expected_type: Optional[str]):
            while self.global_nodes:
                node = self.global_nodes[0]
                if node.get("_consumed"):
                    self.global_nodes.popleft()
                    continue
                node_type = node.get("type")
                if expected_type and node_type == expected_type:
                    break
                if node_type in self.placeholder_types:
                    self.global_nodes.popleft()
                    self._emit_onnx_placeholder(node)
                    continue
                break

        def flush_remaining_onnx_nodes(self):
            while self.global_nodes:
                node = self.global_nodes.popleft()
                if node.get("_consumed"):
                    continue
                self._emit_onnx_placeholder(node)

        def _pop_queue(self, queue: deque) -> Optional[Dict[str, Any]]:
            while queue:
                node = queue.popleft()
                if not node.get("_consumed"):
                    node["_consumed"] = True
                    return node
            return None

        def _pop_by_name(self, name: str) -> Optional[Dict[str, Any]]:
            if not name:
                return None
            canonical = canonicalize_onnx_name(name)
            dq = self.name_map.get(canonical)
            if not dq:
                return None
            return self._pop_queue(dq)

        def _pop_by_type_key(self, type_key: Optional[str]) -> Optional[Dict[str, Any]]:
            if not type_key:
                return None
            dq = self.type_key_map.get(type_key)
            if not dq:
                return None
            return self._pop_queue(dq)

        def _resolve_arg(self, arg):
            if _FXNode is not None and isinstance(arg, _FXNode):
                return self.env[arg]
            if isinstance(arg, (list, tuple)):
                resolved = [self._resolve_arg(item) for item in arg]
                return type(arg)(resolved)
            if isinstance(arg, dict):
                return {key: self._resolve_arg(val) for key, val in arg.items()}
            return arg

        def run(self, *args, **kwargs):  # pragma: no cover - 兼容旧版 torch.fx 行为
            self._run_args = args
            self._run_kwargs = kwargs
            return super().run(*args, **kwargs)

        def fetch_args(self, args):  # pragma: no cover - 兼容旧版 PyTorch
            parent = getattr(super(), "fetch_args", None)
            if parent is not None:
                return parent(args)
            return self._resolve_arg(args)

        def fetch_kwargs(self, kwargs):  # pragma: no cover - 兼容旧版 PyTorch
            parent = getattr(super(), "fetch_kwargs", None)
            if parent is not None:
                return parent(kwargs)
            return self._resolve_arg(kwargs)

        def call_placeholder(self, target, args, kwargs):  # pragma: no cover - 兼容旧版 torch.fx
            if target in self._run_kwargs:
                return self._run_kwargs[target]
            idx = self.placeholder_index.get(target)
            if idx is not None and idx < len(self._run_args):
                return self._run_args[idx]
            if self.placeholder_names:
                # fallback: 第一个 placeholder 对应首个参数
                try:
                    idx = self.placeholder_names.index(target)
                    if idx < len(self._run_args):
                        return self._run_args[idx]
                except ValueError:
                    pass
            raise RuntimeError(f"无法解析 placeholder: {target}")

        def call_call_module(self, target, args, kwargs):  # pragma: no cover - 兼容旧版 torch.fx
            module = self.fetch_attr(target)
            return module(*args, **kwargs)

        def call_call_method(self, target, args, kwargs):  # pragma: no cover
            method = getattr(args[0], target)
            return method(*args[1:], **kwargs)

        def call_call_function(self, target, args, kwargs):  # pragma: no cover
            return target(*args, **kwargs)

        def call_output(self, target, args, kwargs):  # pragma: no cover
            return self._resolve_arg(args[0]) if args else None

        def _apply_onnx_attr(self, layer_type: str, attrs: Dict[str, Any], fallback_name: str, fx_index: int, *,
                              hint_names: Optional[List[str]] = None, type_key: Optional[str] = None,
                              node_meta: Optional[Dict[str, Any]] = None):
            selected_node = None
            candidate_order: List[str] = []
            seen_candidates = set()

            def _append_candidate(name: Optional[str]):
                if not name:
                    return
                if name in seen_candidates:
                    return
                seen_candidates.add(name)
                candidate_order.append(name)

            if node_meta:
                _append_candidate(node_meta.get("onnx_hint"))
                _append_candidate(node_meta.get("onnx_name"))
            if hint_names:
                for candidate in hint_names:
                    _append_candidate(candidate)
            if fallback_name:
                _append_candidate(fallback_name)

            normalized_candidates: List[str] = []
            for candidate in candidate_order:
                normalized_candidates.append(candidate)
                node = self._pop_by_name(candidate)
                if node:
                    selected_node = node
                    break
                if ":" in candidate:
                    node = self._pop_by_name(candidate.split(":")[0])
                    if node:
                        selected_node = node
                        break
            if selected_node is None and type_key:
                selected_node = self._pop_by_type_key(type_key)
            if selected_node is None:
                queue = self.attr_map.get(layer_type)
                if queue:
                    selected_node = self._pop_queue(queue)
            if selected_node is None:
                if self.logger:
                    global_remaining = [node.get("name") for node in list(self.global_nodes)[:5]]
                    same_type_queue = self.attr_map.get(layer_type)
                    same_type_remaining = []
                    if same_type_queue:
                        for pending in same_type_queue:
                            if pending.get("_consumed"):
                                continue
                            same_type_remaining.append(pending.get("name"))
                            if len(same_type_remaining) >= 5:
                                break
                    self.logger.warning(
                        "未找到匹配的 ONNX 节点: layer=%s, name=%s, fx_index=%d, type_key=%s, hints=%s, remaining=%s, type_remaining=%s",
                        layer_type,
                        fallback_name,
                        fx_index,
                        type_key,
                        normalized_candidates,
                        global_remaining,
                        same_type_remaining,
                    )
                attrs_out = dict(attrs)
                attrs_out["onnx_mismatch"] = True
                attrs_out["onnx_candidates"] = normalized_candidates
                return fallback_name, attrs_out, None
            name = fallback_name
            attrs_out = attrs
            override_type = None
            if selected_node is not None:
                onnx_attrs = selected_node.get("attrs", {})
                attrs_out = {**attrs, **onnx_attrs}
                node_name = selected_node.get("canonical_name") or selected_node.get("name") or fallback_name
                node_type = selected_node.get("type")
                if node_type:
                    override_type = node_type
                name = node_name
                attrs_out = dict(attrs_out)
                attrs_out["onnx_name"] = selected_node.get("name") or node_name
                attrs_out["onnx_index"] = selected_node.get("index")
            return name, attrs_out, override_type

        def _record(
            self,
            node,
            layer_type: str,
            args,
            kwargs,
            result,
            attrs: Dict[str, Any],
            name_hints: Optional[List[str]] = None,
            metadata: Optional[Dict[str, Any]] = None,
        ):
            tensors_in = _collect_tensors(args)
            tensors_out = _collect_tensors(result)
            synthetic_flags: Dict[str, bool] = {}
            if not tensors_in:
                coerced_in = _coerce_tensors_from(args)
                if coerced_in:
                    tensors_in = coerced_in
                    synthetic_flags["synthetic_inputs"] = True
            if not tensors_in:
                tensors_in = [torch.zeros(1)]
                synthetic_flags["synthetic_inputs"] = True
            if not tensors_out:
                coerced_out = _coerce_tensors_from(result)
                if coerced_out:
                    tensors_out = coerced_out
                    synthetic_flags["synthetic_outputs"] = True
            if not tensors_out:
                tensors_out = [tensors_in[0].clone()]
                synthetic_flags["synthetic_outputs"] = True

            reference_output = tensors_out[0] if tensors_out else None
            if reference_output is not None and layer_type in ELEMENTWISE_LAYER_TYPES:
                broadcasted_inputs: List[torch.Tensor] = []
                for tensor in tensors_in:
                    if isinstance(tensor, torch.Tensor):
                        broadcasted_inputs.append(_broadcast_tensor_to(tensor, reference_output))
                    else:
                        broadcasted_inputs.append(tensor)
                tensors_in = broadcasted_inputs

            primary_input = tensors_in[0]
            input_shape = list(primary_input.shape)
            input_quant = self._quantize_tensor(primary_input)

            extra_inputs_meta: List[Dict[str, Any]] = []
            for idx, tensor in enumerate(tensors_in[1:], start=1):
                if tensor is None:
                    continue
                extra_inputs_meta.append({
                    "index": idx,
                    "shape": list(tensor.shape),
                    "quantized": self._quantize_tensor(tensor),
                })
            if extra_inputs_meta:
                attrs = dict(attrs)
                attrs["extra_inputs"] = extra_inputs_meta

            fx_index = self.fx_counter
            self.fx_counter += 1

            hint_list: List[str] = []
            node_meta = getattr(node, "meta", None)
            if node_meta:
                meta_hint = node_meta.get("onnx_hint")
                if meta_hint:
                    hint_list.append(meta_hint)
                meta_name = node_meta.get("onnx_name")
                if meta_name:
                    hint_list.append(meta_name)
            if name_hints:
                hint_list.extend(name_hints)
            if node.op == "call_module":
                default_name = self.name_mapper(node.target, layer_type)
            else:
                default_name = f"/fx/{node.name}/{layer_type}"
            if node_meta is not None and not node_meta.get("onnx_hint"):
                node_meta["onnx_hint"] = default_name
            hint_list.append(default_name)
            # 去重保持顺序
            seen = set()
            deduped = []
            for candidate in hint_list:
                if candidate in seen or candidate is None:
                    continue
                seen.add(candidate)
                deduped.append(candidate)
            hint_list = deduped
            base_name = hint_list[0]

            type_index = self.type_counters[layer_type]
            self.type_counters[layer_type] += 1
            type_key = f"{layer_type}#{type_index}"
            if node_meta is not None:
                node_meta["onnx_type_key"] = type_key

            self._drain_onnx_placeholders(layer_type)

            base_name, base_attrs, override_type = self._apply_onnx_attr(
                layer_type,
                attrs,
                base_name,
                fx_index,
                hint_names=hint_list,
                type_key=type_key,
                node_meta=node_meta,
            )
            if override_type:
                layer_type = override_type
            if synthetic_flags:
                base_attrs = dict(base_attrs)
                base_attrs.update({k: True for k in synthetic_flags})
            if layer_type == "InstanceNormalization":
                epsilon_val = (
                    base_attrs.get("epsilon")
                    or base_attrs.get("eps")
                    or attrs.get("epsilon")
                    or attrs.get("eps")
                    or 1e-5
                )
                inst_stats = _instance_norm_stats_from_tensor(primary_input, float(epsilon_val))
                if inst_stats:
                    merged = dict(base_attrs)
                    merged.setdefault("epsilon", float(epsilon_val))
                    merged.setdefault("eps", float(epsilon_val))
                    for key, value in inst_stats.items():
                        merged.setdefault(key, value)
                    base_attrs = merged
            if node_meta is not None and not node_meta.get("onnx_name") and not base_attrs.get("onnx_mismatch"):
                node_meta["onnx_name"] = base_name

            total_outputs = len(tensors_out)
            for idx, tensor in enumerate(tensors_out):
                out_shape = list(tensor.shape)
                out_quant = self._quantize_tensor(tensor)
                if total_outputs > 1:
                    out_name = f"{base_name}:{idx}"
                    out_attrs = dict(base_attrs)
                    out_attrs["output_index"] = idx
                    out_attrs["total_outputs"] = total_outputs
                else:
                    out_name = base_name
                    out_attrs = base_attrs

                record = {
                    "name": out_name,
                    "type": layer_type,
                    "input_shape": input_shape,
                    "output_shape": out_shape,
                    "input": input_quant,
                    "output": out_quant,
                    "attrs": out_attrs,
                }
                if (
                    total_outputs == 1
                    and layer_type in VIEW_IDENTITY_LAYER_TYPES
                    and len(record.get("input", [])) == len(record.get("output", []))
                ):
                    # view/reshape 类算子不应在量化阶段引入新的舍入误差
                    if record["output"] != record["input"] and self.logger:
                        self.logger.debug(
                            "[witness] view层 %s 覆盖输出，保证与输入完全一致 (len=%s)",
                            out_name,
                            len(record["input"]),
                        )
                    record["output"] = list(record["input"])
                    if record["attrs"] is out_attrs:
                        out_attrs = dict(out_attrs)
                        record["attrs"] = out_attrs
                    out_attrs["quant_passthrough"] = True
                    out_attrs["view_identity"] = True
                if layer_type.lower() == "relu":
                    raw_input_vals = [int(v) for v in input_quant]
                    relu_out = [max(v, 0) for v in raw_input_vals]
                    record["raw_input"] = raw_input_vals
                    record["raw_output"] = relu_out
                    record["output"] = list(relu_out)
                _apply_integer_quantization(
                    record,
                    metadata,
                    self.quant_scale,
                    self.weight_scale,
                    self.logger,
                )
                self.records.append(record)

        def run_node(self, node):
            args = self.fetch_args(node.args)
            kwargs = self.fetch_kwargs(node.kwargs)
            result = getattr(self, f"call_{node.op}")(node.target, args, kwargs)
            self.env[node] = result

            if node.op == "call_module":
                module = self.fetch_attr(node.target)
                metadata = extract_layer_metadata(node.target, module)
                layer_type = map_layer_type_to_onnx(metadata.get("layer_type", type(module).__name__))
                attrs = metadata.get("attributes", {}).copy()
                if layer_type == "InstanceNormalization":
                    weights = metadata.get("weights") or {}
                    if weights:
                        attrs = {**weights, **attrs}
                self._record(node, layer_type, args, kwargs, result, attrs, metadata=metadata)
            elif node.op == "call_function" and node.target in FX_ONLY_TARGETS:
                # 纯 FX 辅助节点（例如 tuple getitem）不计入 witness
                pass
            elif node.op == "call_function" and node.target in FUNCTIONAL_OP_TARGETS:
                layer_type, attr_builder = FUNCTIONAL_OP_TARGETS[node.target]
                attrs = attr_builder(args, kwargs, result)
                self._record(node, layer_type, args, kwargs, result, attrs, None)
            elif node.op == "call_method" and node.target in METHOD_OP_TARGETS:
                layer_type, attr_builder = METHOD_OP_TARGETS[node.target]
                attrs = attr_builder(args, kwargs, result)
                self._record(node, layer_type, args, kwargs, result, attrs, None)
            elif node.op == "get_attr":
                value = self.fetch_attr(node.target)
                attrs = {"attr_name": node.target}
                self._record(node, "Constant", (), {}, value, attrs, None)

            return result
else:
    class _FXWitnessInterpreter:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("torch.fx.Interpreter 不可用，无法捕获函数式算子")


def _dump_witness_json(
        path: Path,
        layers: List[Dict[str, Any]],
        input_data: torch.Tensor,
        output_data: torch.Tensor,
        quant_scale: int,
        qmin: int,
        qmax: int,
        *,
        scale_tag: str,
) -> None:
    model_input_q = (
        (input_data * quant_scale)
        .clamp(qmin, qmax)
        .long()
        .cpu()
        .flatten()
        .tolist()
    )
    model_output_q = (
        (output_data * quant_scale)
        .clamp(qmin, qmax)
        .long()
        .cpu()
        .flatten()
        .tolist()
    )
    payload = {
        "version": 3,
        "scale_tag": scale_tag,
        "precision_bits": 16,
        "quant_scale": quant_scale,
        "weight_scale": _weight_scale_from_env(),
        "layers": layers,
        "model_input": {
            "shape": list(input_data.shape),
            "quantized": model_input_q,
        },
        "model_output": {
            "shape": list(output_data.shape),
            "quantized": model_output_q,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def export_inference_witness_enhanced(
        model: nn.Module,
        input_data: torch.Tensor,
        target_layers: int,
        witness_path,
        logger=None,
        quant_scale: int = 1024,
        *,
        onnx_nodes: Optional[List[Dict[str, Any]]] = None,
        name_mapper: Optional[Callable[[str, str], str]] = None,
        use_fx: Optional[bool] = None,
        fx_dump_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    捕获 PyTorch 激活并生成与 ONNX 层数对齐的 witness。

    Args:
        model: PyTorch 模型
        input_data: 输入张量
        target_layers: 目标 ONNX 节点数
        witness_path: 输出 JSON 路径
        logger: 日志
        quant_scale: 量化因子
        onnx_nodes: 可选的 ONNX 节点属性（extract_onnx_node_attrs 返回值）
        name_mapper: 自定义层命名函数
    """
    import torch

    if use_fx is None:
        env_flag = os.environ.get("PROXYZK_USE_FX_CAPTURE", "1")
        use_fx = env_flag not in {"0", "false", "False"}

    fx_available = symbolic_trace is not None and Interpreter is not None
    if not use_fx or not fx_available:
        if logger:
            logger.warning("FX 捕获不可用，退回 Hook 模式 (use_fx=%s, fx_available=%s)", use_fx, fx_available)
        return _export_witness_via_hooks(
            model=model,
            input_data=input_data,
            target_layers=target_layers,
            witness_path=witness_path,
            logger=logger,
            quant_scale=quant_scale,
        )

    qmin, qmax = -32768, 32767
    if logger is None:
        logger = logging.getLogger(__name__)

    device = input_data.device
    fx_dump_path = Path(fx_dump_path) if fx_dump_path else None
    traced = _get_traced_graph(model)
    traced = traced.to(device)
    traced.eval()

    attr_map: Dict[str, deque] = defaultdict(deque)
    shared_onnx_nodes: List[Dict[str, Any]] = []
    if onnx_nodes:
        for node in onnx_nodes:
            node_copy = copy.deepcopy(node)
            shared_onnx_nodes.append(node_copy)
            node_type = node_copy.get("type")
            if node_type:
                attr_map[node_type].append(node_copy)

    interpreter = _FXWitnessInterpreter(
        traced,
        quant_scale=quant_scale,
        logger=logger,
        name_mapper=name_mapper or normalize_layer_name,
        qmin=qmin,
        qmax=qmax,
        onnx_nodes=shared_onnx_nodes,
    )
    weight_scale = interpreter.weight_scale

    with torch.no_grad():
        model_output = interpreter.run(input_data)

    interpreter.flush_remaining_onnx_nodes()
    layers = interpreter.records
    captured_layers = len(layers)
    if target_layers <= 0:
        target_layers = captured_layers

    layers = _align_layer_count(layers, target_layers, logger)
    layers = _reorder_layers_by_onnx_index(layers, logger)
    captured_layers = len(layers)
    if fx_dump_path is not None:
        try:
            _dump_witness_json(
                fx_dump_path,
                layers,
                input_data,
                model_output,
                quant_scale,
                qmin,
                qmax,
                scale_tag="fx_capture",
            )
        except Exception as dump_err:
            logger.warning("写入 FX witness 失败 (%s): %s", fx_dump_path, dump_err)

    logger.info(
        "捕获的 PyTorch 层数: %s, 目标 ONNX 层数: %s",
        captured_layers,
        target_layers
    )
    if captured_layers < target_layers:
        raise RuntimeError(f"捕获层数不足: {captured_layers} < {target_layers}，请回退到 ONNX Runtime witness")

    model_input_q = (input_data * quant_scale).clamp(qmin, qmax).long().cpu().flatten().tolist()
    model_output_q = (model_output * quant_scale).clamp(qmin, qmax).long().cpu().flatten().tolist()

    witness_data = {
        "version": 3,
        "scale_tag": "pytorch_capture",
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
        }
    }

    witness_path = Path(witness_path)
    witness_path.parent.mkdir(parents=True, exist_ok=True)
    witness_path.write_text(json.dumps(witness_data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("✅ 导出 Inference Witness 完成：%s (Layers=%s)", witness_path, len(layers))
    return witness_data


# ==================== 使用示例 ====================

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)


    # 示例：导出层信息
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU()
            self.pool = nn.MaxPool2d(2, 2)
            self.fc = nn.Linear(64 * 14 * 14, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x


    model = SimpleModel()

    # 导出层信息
    layer_info = export_complete_layer_info(
        model,
        "layer_setup/model_layers.json",
        include_weights=True,
        verbose=True
    )

    # 捕获运行时激活
    capture = LayerActivationCapture(model)
    capture.register_hooks()

    dummy_input = torch.randn(1, 3, 28, 28)
    output = capture.capture(dummy_input)

    capture.export_witness(
        dummy_input,
        output,
        "layer_setup/inference_witness.json",
        quant_scale=1024
    )

    capture.remove_hooks()

    print("\n✅ 导出完成!")
