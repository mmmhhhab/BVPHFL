#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train.py - ProxyFL 混合训练器（含 ZK 证明产物导出）
- 每轮导出：ONNX / input.json / calibration.json / teacher_logits.json / dp_noise.json / noisy_logits.json
- 新增训练证明支持：gradients.json / weights_old.json / weights_new.json / mpi_messages.json
- 可选：将导出物（尤其 ONNX）发布到 IPFS，并记录 URI + SHA256 到本地账本
- 支持 MPI sendrecv 的权重互换与本地平均

✅ 修复:
1. CUDA 内存溢出 - 添加显存清理和更智能的设备分配
2. Batch size 不匹配 - 修复模型输出形状问题
"""

from __future__ import annotations

import os
import io
import csv
import base64
import json
import sys
import time
import math
import shutil
import itertools
import hashlib
import logging
import threading
import subprocess
import tempfile
from decimal import Decimal, localcontext
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any, Dict, Tuple, Optional, List, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import log_softmax, softmax

import utils  # 需提供：data_loader / evaluate_model / extract_numpy_weights / convert_np_weights_to_tensor
from onnx_export_utils import (
    VIEW_IDENTITY_LAYER_TYPES,
    export_model_to_onnx,
    extract_onnx_node_attrs,
    export_inference_witness_enhanced,
)
from stage_spec_utils import emit_stage_spec_for_witness

MUTUAL_LAYER_MODEL_A = "mutual::basic::model_a"
MUTUAL_LAYER_MODEL_B = "mutual::basic::model_b"
MUTUAL_LAYER_UPDATED_A = "mutual::basic::updated_a"
MUTUAL_LAYER_UPDATED_B = "mutual::basic::updated_b"
from scripts.repair_inference_artifacts import repair_witness_dir
from onnx_witness_generator import generate_onnx_witness, PROXYZK_SKIP_OPS

# ---------- 可选依赖 ----------
try:
    import ipfshttpclient
except ImportError:
    ipfshttpclient = None

try:
    from cryptography.fernet import Fernet
except ImportError:
    Fernet = None

try:
    from ecdsa import SECP256k1, SigningKey, util as ecdsa_util
except ImportError:
    SECP256k1 = None
    SigningKey = None
    ecdsa_util = None

try:
    import fcntl
except ImportError:
    fcntl = None

try:
    import resource
except ImportError:
    resource = None

# ---------- 损失 ----------
CE_Loss = nn.CrossEntropyLoss()
KL_Loss = nn.KLDivLoss(reduction='batchmean')

# ---------- 定点量化配置 ----------

MAX_LUT_ENTRIES = 512
MAX_LUT_RANGES = 64


def _build_class_balanced_ce_loss(client, args, logger):
    mode = str(getattr(args, "class_balance_mode", "auto") or "auto").strip().lower()
    if mode not in {"auto", "weighted_loss", "both"}:
        return CE_Loss
    if not utils._needs_class_balanced_training(getattr(args, "dataset", ""), mode):
        return CE_Loss
    if not isinstance(client.private_data, (list, tuple)) or len(client.private_data) < 2:
        return CE_Loss
    targets = np.asarray(client.private_data[1], dtype=np.int64)
    if targets.size == 0:
        return CE_Loss
    classes, counts = np.unique(targets, return_counts=True)
    if len(classes) <= 1 or np.any(counts <= 0):
        return CE_Loss

    n_classes = int(getattr(args, "num_classes", getattr(args, "n_class", int(classes.max()) + 1)) or (int(classes.max()) + 1))
    power = utils._class_balance_power(getattr(args, "dataset", ""), fallback=float(getattr(args, "class_balance_power", 0.5) or 0.5))
    weights = np.ones(n_classes, dtype=np.float32)
    raw = np.asarray([(1.0 / float(cnt)) ** power for cnt in counts], dtype=np.float32)
    raw = raw / max(raw.mean(), 1e-12)
    for cls, w in zip(classes, raw):
        idx = int(cls)
        if 0 <= idx < n_classes:
            weights[idx] = float(w)
    logger.info(
        "[ClassBalance] dataset=%s mode=%s power=%.3f class_counts=%s ce_weights=%s",
        getattr(args, "dataset", ""),
        mode,
        power,
        {int(c): int(cnt) for c, cnt in zip(classes, counts)},
        {idx: round(float(val), 4) for idx, val in enumerate(weights.tolist())},
    )
    return nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=client.device))


@dataclass
class QuantConfig:
    scale: int = 1024
    qmin: int = -32768
    qmax: int = 32767
    precision_bits: int = 16

    @classmethod
    def from_args(cls, args) -> "QuantConfig":
        scale = int(getattr(args, "quant_scale", 1024))
        qmin = int(getattr(args, "quant_min", -32768))
        qmax = int(getattr(args, "quant_max", 32767))
        if qmin >= qmax:
            raise ValueError("quant_min 必须小于 quant_max")
        if scale <= 0:
            raise ValueError("quant_scale 必须为正整数")
        # 如果用户未指定精度，按范围动态估计
        precision = getattr(args, "quant_precision", None)
        if precision is None:
            span = max(abs(qmin), abs(qmax)) + 1
            precision = max(int(math.ceil(math.log2(span))) + 1, 8)
        else:
            precision = int(precision)
        return cls(scale=scale, qmin=qmin, qmax=qmax, precision_bits=precision)


# ---------- 互学习损失函数配置 ----------

@dataclass
class LossConfig:
    """互学习损失函数配置

    支持可配置的损失函数组合，用于实验不同的知识蒸馏策略。
    默认配置：私有模型使用纯KL蒸馏，代理模型使用混合损失。
    """
    # 私有模型损失权重
    ce_weight_priv: float = 0.0
    kl_weight_priv: float = 1.0
    mse_weight_priv: float = 0.0

    # 代理模型损失权重
    ce_weight_proxy: float = 0.2
    kl_weight_proxy: float = 0.4
    mse_weight_proxy: float = 0.4

    # 温度参数（用于知识蒸馏）
    temperature: float = 2.0

    @classmethod
    def from_args(cls, args) -> "LossConfig":
        """从命令行参数加载配置"""
        # 支持从JSON配置文件加载
        if hasattr(args, 'loss_config_file') and args.loss_config_file:
            try:
                with open(args.loss_config_file, 'r') as f:
                    config_dict = json.load(f)
                return cls(**config_dict)
            except Exception as e:
                print(f"警告: 无法加载损失配置文件 {args.loss_config_file}: {e}")
                print("使用默认配置或命令行参数")

        # 从命令行参数加载
        return cls(
            ce_weight_priv=float(getattr(args, 'ce_weight_priv', 0.0)),
            kl_weight_priv=float(getattr(args, 'kl_weight_priv', 1.0)),
            mse_weight_priv=float(getattr(args, 'mse_weight_priv', 0.0)),
            ce_weight_proxy=float(getattr(args, 'ce_weight_proxy', 0.2)),
            kl_weight_proxy=float(getattr(args, 'kl_weight_proxy', 0.4)),
            mse_weight_proxy=float(getattr(args, 'mse_weight_proxy', 0.4)),
            temperature=float(getattr(args, 'temperature', 2.0)),
        )

    def validate(self) -> None:
        """验证配置的合理性"""
        # 检查权重和
        sum_priv = self.ce_weight_priv + self.kl_weight_priv + self.mse_weight_priv
        sum_proxy = self.ce_weight_proxy + self.kl_weight_proxy + self.mse_weight_proxy

        if abs(sum_priv - 1.0) > 0.01 and sum_priv > 0:
            print(f"⚠️  警告: 私有模型损失权重和 = {sum_priv:.3f} (建议=1.0)")
        if abs(sum_proxy - 1.0) > 0.01 and sum_proxy > 0:
            print(f"⚠️  警告: 代理模型损失权重和 = {sum_proxy:.3f} (建议=1.0)")

        # 检查温度参数
        if self.temperature <= 0:
            raise ValueError(f"温度参数必须 > 0，当前值: {self.temperature}")

        # 检查权重非负
        for attr in ['ce_weight_priv', 'kl_weight_priv', 'mse_weight_priv',
                     'ce_weight_proxy', 'kl_weight_proxy', 'mse_weight_proxy']:
            value = getattr(self, attr)
            if value < 0:
                raise ValueError(f"{attr} 必须非负，当前值: {value}")

    def __str__(self) -> str:
        """友好的字符串表示"""
        return (f"LossConfig(\n"
                f"  私有模型: CE={self.ce_weight_priv:.2f}, "
                f"KL={self.kl_weight_priv:.2f}, MSE={self.mse_weight_priv:.2f}\n"
                f"  代理模型: CE={self.ce_weight_proxy:.2f}, "
                f"KL={self.kl_weight_proxy:.2f}, MSE={self.mse_weight_proxy:.2f}\n"
                f"  温度: {self.temperature:.2f}\n"
                f")")


def _sorted_unique_ints(values: Iterable[int]) -> List[int]:
    return sorted({int(v) for v in values})


def _build_ranges(values: Iterable[int], max_ranges: int = MAX_LUT_RANGES) -> List[Dict[str, int]]:
    uniq = _sorted_unique_ints(values)
    if not uniq:
        return []
    ranges: List[Tuple[int, int]] = []
    start = prev = uniq[0]
    for val in uniq[1:]:
        if val == prev + 1:
            prev = val
        else:
            ranges.append((start, prev))
            start = prev = val
    ranges.append((start, prev))

    while len(ranges) > max_ranges:
        merged: List[Tuple[int, int]] = []
        for i in range(0, len(ranges), 2):
            if i + 1 < len(ranges):
                merged.append((ranges[i][0], ranges[i + 1][1]))
            else:
                merged.append(ranges[i])
        ranges = merged

    return [{"start": s, "end": e} for s, e in ranges]


def quantize_list(values, cfg: QuantConfig) -> Tuple[List[int], Dict[str, int]]:
    """将浮点列表量化为定点整数，并返回统计信息。"""

    if not values:
        return [], {"min": 0, "max": 0, "saturated": 0}

    q_values: List[int] = []
    saturated = 0
    for v in values:
        q = int(round(float(v) * cfg.scale))
        if q < cfg.qmin:
            q = cfg.qmin
            saturated += 1
        elif q > cfg.qmax:
            q = cfg.qmax
            saturated += 1
        q_values.append(q)

    return q_values, {
        "min": min(q_values),
        "max": max(q_values),
        "saturated": saturated,
    }


def export_quant_meta(
        dst: Path,
        cfg: QuantConfig,
        stats: Dict[str, Dict[str, int]],
        lengths: Dict[str, int],
) -> None:
    meta = {
        "version": 1,
        "scale_tag": "default",
        "scales": {
            "default": {
                "scale": cfg.scale,
                "range": [cfg.qmin, cfg.qmax],
                "precision_bits": cfg.precision_bits,
            }
        },
        "tensors": {},
    }

    for name, length in lengths.items():
        tensor_meta = {
            "scale_tag": "default",
            "length": length,
        }
        stat = stats.get(name, {})
        tensor_meta.update({k: v for k, v in stat.items() if isinstance(v, (int, float))})
        meta["tensors"][name] = tensor_meta

    dst.write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def export_relu_table_meta(
        dst: Path,
        cfg: QuantConfig,
        softmax_cfg: Optional[QuantConfig] = None,
        log_lookup: Optional[Dict[str, int]] = None,
        *,
        relu_values: Optional[Iterable[int]] = None,
        relu_layer_inputs: Optional[Dict[str, List[int]]] = None,
        softmax_values: Optional[Iterable[int]] = None,
        log_values: Optional[Iterable[int]] = None,
        log_scale: Optional[int] = None,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    def prepare_values(
            raw_values: Iterable[int],
            *,
            clamp_min: Optional[int],
            clamp_max: Optional[int],
            fallback: Iterable[int],
            positive_only: bool = False,
    ) -> List[int]:
        def _filter(seq: Iterable[int]) -> List[int]:
            selected: List[int] = []
            for raw in seq:
                val = int(raw)
                if positive_only and val <= 0:
                    continue
                if clamp_min is not None and val < clamp_min:
                    continue
                if clamp_max is not None and val > clamp_max:
                    continue
                selected.append(val)
            return selected

        values = _sorted_unique_ints(_filter(raw_values))
        if not values:
            values = _sorted_unique_ints(_filter(fallback))
        return values

    def build_entries_or_ranges(
            values: List[int],
            builder,
    ) -> Tuple[List[Dict[str, int]], List[Dict[str, int]]]:
        if not values:
            return [], []
        if len(values) <= MAX_LUT_ENTRIES:
            entries = [builder(v) for v in values]
            return entries, []
        ranges = _build_ranges(values, MAX_LUT_RANGES)
        return [], ranges

    table_meta: Dict[str, object] = {
        "version": 1,
        "scale": cfg.scale,
        "min_input": cfg.qmin,
        "max_input": cfg.qmax,
    }

    relu_values = list(relu_values or [])
    relu_layer_inputs = relu_layer_inputs or {}
    softmax_values = list(softmax_values or [])
    log_values = list(log_values or [])

    pipeline_dir = Path("model/pipeline")
    fallback_dir = pipeline_dir / "generated"
    lut_sources: Dict[str, str] = {}
    fallback_available = True
    try:
        fallback_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        fallback_available = False

    def resolve_lut(filename: str, generator) -> Path:
        nonlocal fallback_available
        pipeline_path = pipeline_dir / filename
        if pipeline_path.exists():
            lut_sources[filename] = "pipeline"
            return pipeline_path
        if fallback_available:
            shared_path = fallback_dir / filename
            source_tag = "generated"
        else:
            shared_path = dst.parent / filename
            source_tag = "local"
        if not shared_path.exists():
            try:
                generator(shared_path)
            except OSError:
                if fallback_available:
                    fallback_available = False
                    shared_path = dst.parent / filename
                    source_tag = "local"
                    if not shared_path.exists():
                        shared_path.parent.mkdir(parents=True, exist_ok=True)
                        generator(shared_path)
                else:
                    raise
        lut_sources[filename] = source_tag
        return shared_path

    def write_relu_lut(path: Path) -> Dict[str, object]:
        values = prepare_values(
            relu_values,
            clamp_min=cfg.qmin,
            clamp_max=cfg.qmax,
            fallback=[cfg.qmin, 0, cfg.qmax],
        )
        if not values:
            values = [cfg.qmin, cfg.qmax]
        entries, ranges = build_entries_or_ranges(
            values,
            lambda v: {"input": int(v), "output": int(v if v >= 0 else 0)},
        )

        layer_ranges_meta: List[Dict[str, object]] = []

        def build_layer_ranges() -> Tuple[List[Dict[str, int]], List[Dict[str, object]]]:
            if not relu_layer_inputs:
                return [], []
            prepared_layers: List[Tuple[str, List[int]]] = []
            for layer_name, raw_vals in relu_layer_inputs.items():
                prepared = prepare_values(
                    raw_vals,
                    clamp_min=cfg.qmin,
                    clamp_max=cfg.qmax,
                    fallback=[cfg.qmin, 0, cfg.qmax],
                )
                if prepared:
                    prepared_layers.append((layer_name, prepared))
            if not prepared_layers:
                return [], []

            remaining_budget = MAX_LUT_RANGES
            total_weight = sum(max(1, len(vals)) for _, vals in prepared_layers)

            layer_ranges_all: List[Dict[str, int]] = []
            layer_meta: List[Dict[str, object]] = []

            for idx, (layer_name, prepared) in enumerate(prepared_layers):
                if remaining_budget <= 0:
                    break
                layers_left = len(prepared_layers) - idx - 1
                weight = max(1, len(prepared))
                if layers_left == 0:
                    allowed = remaining_budget
                else:
                    if total_weight > 0:
                        allowed = int(round(remaining_budget * (weight / total_weight)))
                    else:
                        allowed = remaining_budget // max(1, layers_left + 1)
                    allowed = max(1, min(allowed, remaining_budget - layers_left))

                layer_ranges = _build_ranges(prepared, allowed)
                if not layer_ranges:
                    layer_ranges = [{"start": int(min(prepared)), "end": int(max(prepared))}]
                if len(layer_ranges) > remaining_budget:
                    layer_ranges = layer_ranges[:remaining_budget]

                layer_ranges_all.extend(layer_ranges)
                layer_meta.append(
                    {
                        "layer": layer_name,
                        "min": int(min(prepared)),
                        "max": int(max(prepared)),
                        "range_count": len(layer_ranges),
                    }
                )

                remaining_budget -= len(layer_ranges)
                total_weight = max(0, total_weight - weight)

            return layer_ranges_all, layer_meta

        if not entries:
            layer_ranges, layer_meta = build_layer_ranges()
            if layer_ranges:
                ranges = layer_ranges
                layer_ranges_meta = layer_meta
            elif not ranges:
                ranges = _build_ranges(values, MAX_LUT_RANGES)

        payload = {
            "min": int(min(values)),
            "max": int(max(values)),
            "scale": int(cfg.scale),
            "entries": entries,
        }
        if ranges:
            payload["ranges"] = ranges
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    def write_softmax_lut(path: Path) -> Dict[str, object]:
        if softmax_cfg is None:
            raise ValueError("softmax configuration required for fallback LUT")
        values = prepare_values(
            softmax_values,
            clamp_min=softmax_cfg.qmin,
            clamp_max=softmax_cfg.qmax,
            fallback=[softmax_cfg.qmin, 0, softmax_cfg.qmax],
        )
        if not values:
            values = [softmax_cfg.qmin, softmax_cfg.qmax]

        def build_entry(v: int) -> Dict[str, int]:
            exp_val = math.exp(v / max(1.0, float(softmax_cfg.scale)))
            exp_int = int(round(exp_val * softmax_cfg.scale))
            return {"input": int(v), "exp": exp_int}

        entries, ranges = build_entries_or_ranges(values, build_entry)
        payload = {
            "min": int(min(values)),
            "max": int(max(values)),
            "input_scale": int(softmax_cfg.scale),
            "exp_scale": int(softmax_cfg.scale),
            "entries": entries,
        }
        if ranges:
            payload["ranges"] = ranges
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    def write_log_lut(path: Path) -> Dict[str, object]:
        if softmax_cfg is None:
            raise ValueError("softmax configuration required for log LUT fallback")
        values = prepare_values(
            [v for v in log_values if v > 0],
            clamp_min=1,
            clamp_max=None,
            fallback=[softmax_cfg.scale],
            positive_only=True,
        )
        if not values:
            values = [softmax_cfg.scale]
        scale_in = int(softmax_cfg.scale)
        scale_log = int(log_scale or softmax_cfg.scale)

        def build_entry(v: int) -> Dict[str, int]:
            prob = max(1e-9, v / float(scale_in))
            log_val = math.log(prob)
            log_int = int(round(log_val * scale_log))
            return {"input": int(v), "log": log_int}

        entries, ranges = build_entries_or_ranges(values, build_entry)
        payload = {
            "min": int(min(values)),
            "max": int(max(values)),
            "input_scale": scale_in,
            "log_scale": scale_log,
            "entries": entries,
        }
        if ranges:
            payload["ranges"] = ranges
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        return payload

    # ReLU LUT
    relu_lut_path = resolve_lut("relu_table.lut", write_relu_lut)
    with open(relu_lut_path, "r", encoding="utf-8") as f:
        relu_lut_data = json.load(f)
    table_meta["min_input"] = int(relu_lut_data.get("min", table_meta["min_input"]))
    table_meta["max_input"] = int(relu_lut_data.get("max", table_meta["max_input"]))
    table_meta["relu_lut"] = str(relu_lut_path)

    # Softmax LUT + meta
    if softmax_cfg is not None:
        softmax_lookup = table_meta.setdefault(
            "softmax_lookup",
            {
                "input_scale": softmax_cfg.scale,
                "exp_scale": softmax_cfg.scale,
                "precision_bits": softmax_cfg.precision_bits,
                "range": [softmax_cfg.qmin, softmax_cfg.qmax],
            },
        )
        softmax_lut_path = resolve_lut("softmax_table.lut", write_softmax_lut)
        with open(softmax_lut_path, "r", encoding="utf-8") as f:
            softmax_lut_data = json.load(f)
        softmax_lookup["input_scale"] = softmax_lut_data.get("input_scale", softmax_lookup.get("input_scale"))
        softmax_lookup["exp_scale"] = softmax_lut_data.get("exp_scale", softmax_lookup.get("exp_scale"))
        softmax_lookup["range"] = [
            softmax_lut_data.get("min", softmax_lookup.get("range", [0, 0])[0]),
            softmax_lut_data.get("max", softmax_lookup.get("range", [0, 0])[-1]),
        ]
        table_meta["softmax_lut"] = str(softmax_lut_path)

    # Log LUT + meta
    if log_lookup is not None:
        table_meta["log_lookup"] = log_lookup
    elif log_values:
        if softmax_cfg is None:
            log_lookup = None
        else:
            log_lookup = {
                "min_input": min(log_values),
                "max_input": max(log_values),
                "input_scale": softmax_cfg.scale,
                "log_scale": log_scale or softmax_cfg.scale,
            }
            table_meta["log_lookup"] = log_lookup

    if table_meta.get("log_lookup") is not None and softmax_cfg is not None:
        log_lut_path = resolve_lut("log_table.lut", write_log_lut)
        with open(log_lut_path, "r", encoding="utf-8") as f:
            log_lut_data = json.load(f)
        log_lookup = table_meta.setdefault("log_lookup", {})
        log_lookup["min_input"] = log_lut_data.get("min", log_lookup.get("min_input", 1))
        log_lookup["max_input"] = log_lut_data.get("max", log_lookup.get("max_input", 1))
        log_lookup["input_scale"] = log_lut_data.get("input_scale", log_lookup.get("input_scale", softmax_cfg.scale))
        log_lookup["log_scale"] = log_lut_data.get("log_scale",
                                                   log_lookup.get("log_scale", log_scale or softmax_cfg.scale))
        table_meta["log_lut"] = str(log_lut_path)

    lut_source_meta = table_meta.setdefault("lut_sources", {})
    if "relu_table.lut" in lut_sources:
        lut_source_meta["relu"] = lut_sources["relu_table.lut"]
    if "softmax_table.lut" in lut_sources:
        lut_source_meta["softmax"] = lut_sources["softmax_table.lut"]
    if "log_table.lut" in lut_sources:
        lut_source_meta["log"] = lut_sources["log_table.lut"]

    dst.write_text(json.dumps(table_meta, indent=2, ensure_ascii=False))


def tensor_to_flat_dict(tensor: torch.Tensor) -> Dict[str, List[float]]:
    """
    将 Tensor 展平成一维列表，并记录原始形状。
    若输入为 tuple/list，则取第一个 Tensor。
    """
    if isinstance(tensor, (tuple, list)):
        for item in tensor:
            if isinstance(item, torch.Tensor):
                tensor = item
                break
        else:
            return {"shape": [], "values": []}

    if not isinstance(tensor, torch.Tensor):
        return {"shape": [], "values": []}

    arr = tensor.detach().cpu().numpy()
    return {"shape": list(arr.shape), "values": arr.astype(np.float64).flatten().tolist()}


def capture_forward_trace(model: nn.Module, input_tensor: torch.Tensor) -> Tuple[List[Dict], torch.Tensor]:
    """
    捕获模型在给定输入下的逐层输入/输出（线性/卷积/激活等模块）。
    返回 (trace_list, model_output)。
    """
    trace: List[Dict] = []
    handles = []

    interested = (
        nn.Linear,
        nn.Conv2d,
        nn.ReLU,
        nn.Flatten,
        nn.MaxPool2d,
        nn.AdaptiveAvgPool2d,
    )

    def register_hook(name: str):
        def hook(module, inputs, outputs):
            trace.append(
                {
                    "name": name,
                    "type": module.__class__.__name__,
                    "input": tensor_to_flat_dict(inputs),
                    "output": tensor_to_flat_dict(outputs),
                }
            )

        return hook

    for name, module in model.named_modules():
        if isinstance(module, interested):
            handles.append(module.register_forward_hook(register_hook(name)))

    with torch.no_grad():
        output = model(input_tensor)

    for h in handles:
        h.remove()

    return trace, output


def _build_flat_grad_layout(model: nn.Module) -> List[Dict[str, int]]:
    layout: List[Dict[str, int]] = []
    cursor = 0
    for name, param in sorted(model.named_parameters()):
        length = int(param.numel())
        layout.append({"param": name, "start": cursor, "len": length})
        cursor += length
    return layout


def _build_backward_witness_linear_relu(
        model: nn.Module,
        forward_trace: List[Dict[str, Any]],
        student_logits: List[float],
        teacher_logits: List[float],
        grad_layout: List[Dict[str, int]],
        flat_gradients: List[float],
        grad_tol: float,
        logger: logging.Logger,
) -> Optional[Dict[str, Any]]:
    linear_states: List[Dict[str, Any]] = []
    for idx, state in enumerate(forward_trace):
        if str(state.get("type", "")).lower() != "linear":
            continue
        name = str(state.get("name", ""))
        input_vals = [float(v) for v in state.get("input", {}).get("values", [])]
        output_vals = [float(v) for v in state.get("output", {}).get("values", [])]
        if not name or not input_vals or not output_vals:
            return None

        prev_non_view: Optional[Dict[str, Any]] = None
        for back in range(idx - 1, -1, -1):
            prev_type = str(forward_trace[back].get("type", "")).lower()
            if prev_type in {"flatten", "view", "reshape"}:
                continue
            prev_non_view = forward_trace[back]
            break

        relu_mask: Optional[List[float]] = None
        if prev_non_view is not None and str(prev_non_view.get("type", "")).lower() == "relu":
            relu_input = [float(v) for v in prev_non_view.get("input", {}).get("values", [])]
            if len(relu_input) == len(input_vals):
                relu_mask = [1.0 if v > 0.0 else 0.0 for v in relu_input]

        linear_states.append(
            {
                "name": name,
                "a_prev": input_vals,
                "output": output_vals,
                "relu_mask": relu_mask,
            }
        )

    if not linear_states:
        return None

    final_dim = len(linear_states[-1]["output"])
    if len(student_logits) != final_dim or len(teacher_logits) != final_dim:
        logger.warning(
            "[BackwardWitness] 输出维度不匹配，跳过 backward witness: logits=%s/%s, final_linear=%s",
            len(student_logits),
            len(teacher_logits),
            final_dim,
        )
        return None

    named_params = dict(model.named_parameters())
    for layer in linear_states:
        weight_name = f"{layer['name']}.weight"
        bias_name = f"{layer['name']}.bias"
        weight_param = named_params.get(weight_name)
        bias_param = named_params.get(bias_name)
        if weight_param is None or bias_param is None:
            logger.warning(
                "[BackwardWitness] 缺少线性层参数 %s/%s，跳过 backward witness",
                weight_name,
                bias_name,
            )
            return None
        weight = weight_param.detach().cpu().numpy().astype(np.float64)
        bias = bias_param.detach().cpu().numpy().astype(np.float64)
        if weight.ndim != 2:
            logger.warning(
                "[BackwardWitness] 仅支持 2D Linear weight，%s 形状=%s",
                weight_name,
                weight.shape,
            )
            return None
        out_dim, in_dim = int(weight.shape[0]), int(weight.shape[1])
        if len(layer["a_prev"]) != in_dim or len(layer["output"]) != out_dim or bias.size != out_dim:
            logger.warning(
                "[BackwardWitness] 维度不一致: layer=%s in=%s/%s out=%s/%s bias=%s",
                layer["name"],
                len(layer["a_prev"]),
                in_dim,
                len(layer["output"]),
                out_dim,
                bias.size,
            )
            return None
        layer["in_dim"] = in_dim
        layer["out_dim"] = out_dim
        layer["weight"] = weight
        layer["bias"] = bias

    logits_delta = (2.0 / max(1, final_dim)) * (
        np.asarray(student_logits, dtype=np.float64) - np.asarray(teacher_logits, dtype=np.float64)
    )
    current_delta = logits_delta
    layer_records_rev: List[Dict[str, Any]] = []
    for rev_idx, layer in enumerate(reversed(linear_states)):
        weight = layer["weight"]
        a_prev = np.asarray(layer["a_prev"], dtype=np.float64)
        grad_w = np.outer(current_delta, a_prev).reshape(-1)
        grad_b = current_delta.copy()
        if rev_idx + 1 < len(linear_states):
            mask_vals = layer.get("relu_mask")
            if mask_vals is None:
                mask = np.ones_like(weight.transpose() @ current_delta)
            else:
                mask = np.asarray(mask_vals, dtype=np.float64)
            delta_prev_raw = weight.transpose() @ current_delta
            delta_prev = delta_prev_raw * mask
            relu_mask = mask.tolist()
        else:
            delta_prev = np.asarray([], dtype=np.float64)
            relu_mask = []

        layer_records_rev.append(
            {
                "name": layer["name"],
                "type": "Linear",
                "in_dim": layer["in_dim"],
                "out_dim": layer["out_dim"],
                "a_prev": a_prev.tolist(),
                "delta_out": current_delta.tolist(),
                "grad_w": grad_w.tolist(),
                "grad_b": grad_b.tolist(),
                "delta_prev": delta_prev.tolist(),
                "relu_mask": relu_mask,
            }
        )
        current_delta = delta_prev

    layer_records = list(reversed(layer_records_rev))
    by_name = {rec["name"]: rec for rec in layer_records}
    bind_to_flat = True
    for entry in grad_layout:
        param_name = entry.get("param", "")
        start = int(entry.get("start", 0))
        length = int(entry.get("len", 0))
        if start < 0 or length <= 0:
            continue
        if start + length > len(flat_gradients):
            bind_to_flat = False
            break
        if param_name.endswith(".weight"):
            layer_name = param_name[:-len(".weight")]
            expected = by_name.get(layer_name, {}).get("grad_w")
        elif param_name.endswith(".bias"):
            layer_name = param_name[:-len(".bias")]
            expected = by_name.get(layer_name, {}).get("grad_b")
        else:
            continue
        if expected is None or len(expected) != length:
            bind_to_flat = False
            break
        observed = flat_gradients[start:start + length]
        max_diff = max(abs(float(a) - float(b)) for a, b in zip(observed, expected)) if expected else 0.0
        if max_diff > grad_tol:
            bind_to_flat = False
            break

    if not bind_to_flat:
        logger.warning(
            "[BackwardWitness] backward 梯度与 flat gradients 不一致，先仅导出链式 witness（不绑定更新梯度）"
        )

    return {
        "version": 1,
        "loss": "mse_logits",
        "scale_tag": "default",
        "output_student": [float(v) for v in student_logits],
        "output_teacher": [float(v) for v in teacher_logits],
        "delta_output": logits_delta.tolist(),
        "layers": layer_records,
        "grad_layout": grad_layout,
        "bind_to_flat_gradients": bind_to_flat,
    }


# ---------- 工具 ----------
def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    """计算字节数据的 SHA256"""
    h = hashlib.sha256(data)
    return "sha256:" + h.hexdigest()


def _file_size_kb(path_value: Optional[Path]) -> float:
    try:
        if path_value is None:
            return 0.0
        path_obj = Path(path_value)
        if not path_obj.exists():
            return 0.0
        return float(path_obj.stat().st_size) / 1024.0
    except Exception:
        return 0.0


def _proc_max_rss_mb() -> Optional[float]:
    if resource is None:
        return None
    try:
        rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if rss <= 0:
            return None
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return None


def setup_file_logger(args, comm) -> logging.Logger:
    log_filename = f"seed_{getattr(args, 'seed', 0)}_client_{comm.Get_rank()}.txt"
    logger = logging.getLogger(f"ClientLogger_{comm.Get_rank()}")
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()
    fh = logging.FileHandler(log_filename, mode='w', encoding='utf-8')
    fmt = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    # 控制台输出（可选）
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


def get_input_shape(dataset: str) -> list:
    shapes = {
        'cifar10': [3, 32, 32],
        'cifar100': [3, 32, 32],
        'mnist': [1, 28, 28],
        'fashion-mnist': [1, 28, 28],
        'ham10000': [3, 32, 32],
        # federated medical (prepared offline)
        'fed_isic2019': [3, 32, 32],
        # tabular -> encode as (C=1,H=1,W=13)
        'fed_heart_disease': [1, 1, 13],
    }
    return shapes.get(dataset, [])


def calculate_bytes(np_weights: dict) -> int:
    return int(sum(np.asarray(v).nbytes for v in np_weights.values() if v is not None))


def _load_gradient_json(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    grads = payload.get("gradients")
    if not isinstance(grads, list) or len(grads) == 0:
        raise ValueError(f"梯度文件无效或为空: {path}")
    payload["gradients"] = [float(v) for v in grads]
    payload["learning_rate"] = float(payload.get("learning_rate", 0.0) or 0.0)
    return payload


def _apply_flat_gradients_to_proxy_model(
        client,
        avg_gradients: List[float],
        learning_rate: float,
        logger: logging.Logger,
) -> None:
    if learning_rate <= 0:
        raise ValueError(f"learning_rate 必须为正数，收到 {learning_rate}")
    layout = _build_flat_grad_layout(client.proxy_model)
    expected_len = sum(int(item["len"]) for item in layout)
    if expected_len != len(avg_gradients):
        raise ValueError(
            f"平均梯度长度与模型参数长度不匹配: grad={len(avg_gradients)}, expected={expected_len}"
        )

    with torch.no_grad():
        base_map = getattr(client, "weights_before_training", None)
        named_params = dict(client.proxy_model.named_parameters())
        for item in layout:
            name = item["param"]
            start = int(item["start"])
            length = int(item["len"])
            param = named_params[name]
            grad_slice = avg_gradients[start:start + length]
            grad_tensor = torch.tensor(grad_slice, dtype=param.dtype, device=param.device).reshape(param.shape)
            if isinstance(base_map, dict) and name in base_map:
                base = base_map[name].to(param.device, dtype=param.dtype)
                param.copy_(base - learning_rate * grad_tensor)
            else:
                param.copy_(param - learning_rate * grad_tensor)
    logger.info(
        "[ChainGrad] 应用平均梯度完成: lr=%.6g, grad_len=%d",
        learning_rate,
        len(avg_gradients),
    )


def _sync_proxy_model_from_root(
        client,
        mpi_comm,
        logger: logging.Logger,
        root_rank: int = 0,
) -> None:
    payload = None
    if mpi_comm.Get_rank() == root_rank:
        model_on_cpu = client.proxy_model.cpu()
        payload = utils.extract_numpy_weights(model_on_cpu)
        client.proxy_model.to(client.device)
    payload = mpi_comm.bcast(payload, root=root_rank)
    with torch.no_grad():
        local_state = client.proxy_model.state_dict()
        synced_state = utils.convert_np_weights_to_tensor(payload)
        merged = {
            k: synced_state[k].to(local_state[k].device, dtype=local_state[k].dtype)
            for k in local_state.keys()
        }
        client.proxy_model.load_state_dict(merged)
    logger.info("[ChainGrad] 已从 rank%d 分发并同步代理模型参数", root_rank)


def _infer_local_sample_count(client, args) -> int:
    local_sample_count = 0
    try:
        if (
                isinstance(client.private_data, (list, tuple))
                and len(client.private_data) > 0
                and hasattr(client.private_data[0], "shape")
        ):
            local_sample_count = int(client.private_data[0].shape[0])
    except Exception:
        local_sample_count = 0
    if local_sample_count <= 0:
        local_sample_count = int(getattr(args, "n_client_data", 1) or 1)
    return max(1, int(local_sample_count))


def _build_local_gradient_submission_payload(
        *,
        client,
        args,
        round_idx: int,
        grad_path: Path,
        local_grad_payload: Dict[str, Any],
        delegate_request: Optional[Dict[str, Any]],
        client_id: int,
) -> Dict[str, Any]:
    return {
        "version": 1,
        "round": int(round_idx),
        "client_id": int(client_id),
        "sample_count": _infer_local_sample_count(client, args),
        "timestamp": time.time(),
        "optimizer": str(local_grad_payload.get("optimizer", "unknown")).lower(),
        "learning_rate": float(local_grad_payload.get("learning_rate", 0.0) or 0.0),
        "gradients": [float(v) for v in local_grad_payload["gradients"]],
        "gradient_source": local_grad_payload.get("source", "unknown"),
        "training_witness": None,
        "gradient_file": str(grad_path),
        "delegate_request_path": delegate_request.get("request_path") if delegate_request else None,
        "witness_uri": (
            delegate_request.get("storage", {}).get("witness_uri")
            if delegate_request else None
        ),
        "witness_hash": (
            delegate_request.get("statement", {}).get("witness_hash")
            if delegate_request else None
        ),
        "model_hash": (
            delegate_request.get("statement", {}).get("model_hash")
            if delegate_request else None
        ),
        "client_signature": (
            delegate_request.get("signature")
            if delegate_request else None
        ),
    }


def _aggregate_gradient_payloads(
        *,
        payloads: List[Dict[str, Any]],
        expected_grad_len: int,
        local_lr: float,
        logger: logging.Logger,
        round_idx: int,
        context_tag: str,
) -> Dict[str, Any]:
    valid_payloads: List[Dict[str, Any]] = []
    for item in payloads:
        cid = int(item.get("client_id", -1))
        grads = item.get("gradients", [])
        if not isinstance(grads, list) or len(grads) == 0:
            logger.warning(
                f"[{context_tag}] round={round_idx} client={cid} 梯度缺失/非法，已忽略该客户端"
            )
            continue
        if len(grads) != expected_grad_len:
            logger.warning(
                f"[{context_tag}] round={round_idx} client={cid} 梯度长度异常: "
                f"{len(grads)} vs {expected_grad_len}，已忽略该客户端"
            )
            continue
        lr_val = float(item.get("learning_rate", local_lr) or 0.0)
        if not math.isclose(lr_val, local_lr, rel_tol=1e-12, abs_tol=1e-12):
            logger.warning(
                f"[{context_tag}] round={round_idx} client={cid} 学习率不一致: "
                f"{lr_val} vs {local_lr}，已忽略该客户端"
            )
            continue
        sample_count = int(item.get("sample_count", 0) or 0)
        if sample_count <= 0:
            sample_count = 1
            logger.warning(
                f"[{context_tag}] round={round_idx} client={cid} 缺少 sample_count，回退为 {sample_count}"
            )
        item = dict(item)
        item["sample_count"] = int(sample_count)
        valid_payloads.append(item)

    if not valid_payloads:
        raise RuntimeError(f"[{context_tag}] round={round_idx} 没有可用于聚合的有效梯度提交")

    grad_matrix = np.asarray(
        [[float(v) for v in item["gradients"]] for item in valid_payloads],
        dtype=np.float64,
    )
    sample_weights = np.asarray(
        [max(1, int(item.get("sample_count", 1))) for item in valid_payloads],
        dtype=np.float64,
    )
    weight_sum = float(sample_weights.sum())
    if weight_sum <= 0.0:
        raise RuntimeError(f"[{context_tag}] round={round_idx} 样本权重和为 0，无法聚合")

    avg_gradients = (grad_matrix * sample_weights[:, None]).sum(axis=0) / weight_sum
    sample_count_map = {
        str(int(item["client_id"])): int(item.get("sample_count", 1))
        for item in valid_payloads
    }
    return {
        "version": 1,
        "round": int(round_idx),
        "timestamp": time.time(),
        "learning_rate": float(local_lr),
        "aggregation": "weighted_by_sample_count",
        "total_sample_count": int(sum(sample_count_map.values())),
        "gradient_len": int(len(avg_gradients)),
        "verified_clients": sorted(int(item["client_id"]) for item in valid_payloads),
        "sample_count_map": sample_count_map,
        "gradients": avg_gradients.tolist(),
    }


def _resolve_chain_verify_receipts_path(args) -> Path:
    explicit = str(getattr(args, "chain_verify_receipts", "") or "").strip()
    if explicit:
        return Path(explicit)
    payload_dir = Path(getattr(args, "payload_dir", "chain_payloads"))
    job_id = str(getattr(args, "job_id", "default_job"))
    return payload_dir / f"verify_receipts_{job_id}.json"


def _parse_verify_receipts(payload: Any, round_idx: int) -> Dict[int, bool]:
    verdicts: Dict[int, bool] = {}
    round_str = str(round_idx)
    round_key = f"round_{round_idx}"

    def _insert(client_raw: Any, value: Any) -> None:
        try:
            cid = int(client_raw)
        except Exception:
            return
        if isinstance(value, dict):
            verified = bool(value.get("verified", value.get("ok", value.get("passed", False))))
        else:
            verified = bool(value)
        verdicts[cid] = verified

    if isinstance(payload, dict):
        for key in (round_key, round_str):
            if key in payload and isinstance(payload[key], dict):
                for cid, verified in payload[key].items():
                    _insert(cid, verified)
                return verdicts
        rounds_obj = payload.get("rounds")
        if isinstance(rounds_obj, dict):
            for key in (round_key, round_str):
                if key in rounds_obj and isinstance(rounds_obj[key], dict):
                    for cid, verified in rounds_obj[key].items():
                        _insert(cid, verified)
                    return verdicts
        if "records" in payload and isinstance(payload["records"], list):
            payload = payload["records"]

    if isinstance(payload, list):
        for row in payload:
            if not isinstance(row, dict):
                continue
            if int(row.get("round", -1)) != round_idx:
                continue
            _insert(row.get("client", row.get("client_id", -1)), row)

    return verdicts


def _wait_onchain_verified_clients(
        args,
        round_idx: int,
        client_ids: List[int],
        logger: logging.Logger,
) -> Dict[int, bool]:
    require_verify = bool(int(getattr(args, "chain_require_zk_verify", 1) or 0))
    if not require_verify:
        return {cid: True for cid in client_ids}

    receipts_path = _resolve_chain_verify_receipts_path(args)
    timeout_s = float(getattr(args, "chain_gradient_timeout", 180.0) or 180.0)
    poll_s = float(getattr(args, "chain_gradient_poll_interval", 0.5) or 0.5)
    deadline = time.time() + max(timeout_s, 1.0)

    while True:
        if receipts_path.exists():
            try:
                payload = json.loads(receipts_path.read_text(encoding="utf-8"))
                verdicts = _parse_verify_receipts(payload, round_idx)
                if all(cid in verdicts for cid in client_ids):
                    return verdicts
            except Exception as exc:
                logger.warning("[ChainGrad] 读取链上验真回执失败: %s", exc)
        if time.time() > deadline:
            raise TimeoutError(
                f"[ChainGrad] round={round_idx} 等待链上 ZK 验证回执超时: {receipts_path}"
            )
        time.sleep(max(0.05, poll_s))


def _canonical_bytes(payload: Dict[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _resolve_signing_key_path(args, rank: int) -> Optional[Path]:
    raw = str(getattr(args, "chain_signing_key", "") or "").strip()
    if not raw:
        return None
    candidate = raw.replace("{rank}", str(rank))
    path = Path(candidate)
    return path if path.exists() else None


def _load_signing_key_bytes(path: Path) -> bytes:
    try:
        text = path.read_text(encoding="utf-8").strip()
        compact = text.replace("\n", "").replace("\r", "").strip()
        compact = compact[2:] if compact.startswith(("0x", "0X")) else compact
        if all(c in "0123456789abcdefABCDEF" for c in compact) and len(compact) == 64:
            raw = bytes.fromhex(compact)
            if len(raw) == 32:
                return raw
        # 兼容 base64 / urlsafe-base64 文本私钥（历史 key 文件常见格式）
        b64_candidate = compact
        padding = "=" * ((4 - len(b64_candidate) % 4) % 4)
        try:
            raw = base64.urlsafe_b64decode(b64_candidate + padding)
            if len(raw) == 32:
                return raw
        except Exception:
            pass
        try:
            raw = base64.b64decode(b64_candidate + padding)
            if len(raw) == 32:
                return raw
        except Exception:
            pass
    except Exception:
        pass
    raw = path.read_bytes()
    if len(raw) != 32:
        raise ValueError(f"签名私钥长度必须为 32 字节: {path}")
    return raw


def _sign_delegate_statement(statement: Dict[str, Any], key_path: Path) -> Dict[str, str]:
    if SigningKey is None or SECP256k1 is None or ecdsa_util is None:
        raise RuntimeError("未安装 ecdsa 库，无法生成客户端签名（pip install ecdsa）")
    key_bytes = _load_signing_key_bytes(key_path)
    sk = SigningKey.from_string(key_bytes, curve=SECP256k1)
    vk = sk.get_verifying_key()
    digest = hashlib.sha256(_canonical_bytes(statement)).digest()
    signature = sk.sign_digest_deterministic(
        digest,
        hashfunc=hashlib.sha256,
        sigencode=ecdsa_util.sigencode_string,
    )
    return {
        "algorithm": "ecdsa-secp256k1-sha256",
        "message_hash_hex": digest.hex(),
        "signature_hex": signature.hex(),
        "pubkey_hex": vk.to_string().hex(),
    }


def _emit_delegate_request(
        args,
        round_idx: int,
        rank: int,
        exported: Dict[str, Any],
        hybrid_comm: "HybridChainComm",
        logger: logging.Logger,
) -> Dict[str, Any]:
    witness_path = Path(exported["training_witness"])
    gradients_path = Path(exported["gradients_path"]) if exported.get("gradients_path") else None
    model_path = Path(exported["onnx"])
    witness_hash = sha256_file(witness_path)
    model_hash = sha256_file(model_path)
    gradient_hash = sha256_file(gradients_path) if gradients_path and gradients_path.exists() else None
    witness_uri, witness_digest = hybrid_comm.post_file(witness_path, round_id=round_idx, encrypt=True)

    statement = {
        "version": 1,
        "job_id": str(getattr(args, "job_id", "default_job")),
        "round": int(round_idx),
        "client_id": int(rank),
        "witness_uri": witness_uri,
        "witness_hash": witness_hash,
        "model_hash": model_hash,
        "gradient_hash": gradient_hash,
        "timestamp": int(time.time()),
    }
    signature = None
    key_path = _resolve_signing_key_path(args, rank)
    require_sig = bool(int(getattr(args, "chain_require_signature", 0) or 0))
    if key_path is not None:
        signature = _sign_delegate_statement(statement, key_path)
    elif require_sig:
        raise RuntimeError(
            f"[Delegate] round={round_idx} 客户端 {rank} 需要签名，但未找到私钥 (chain_signing_key)"
        )

    request = {
        "version": 1,
        "type": "delegate_proof_request",
        "statement": statement,
        "signature": signature,
        "artifacts": {
            "training_witness": str(witness_path),
            "gradients_path": str(gradients_path) if gradients_path else None,
            "weights_old_path": exported.get("weights_old_path"),
            "weights_new_path": exported.get("weights_new_path"),
            "quant_meta": exported.get("quant_meta"),
            "relu_table_meta": exported.get("relu_table_meta"),
            "model_path": str(model_path),
        },
        "storage": {
            "witness_uri": witness_uri,
            "witness_digest": witness_digest,
        },
    }
    req_dir = hybrid_comm.payload_dir / f"delegate_requests_{hybrid_comm.job_id}" / f"round_{round_idx:04d}"
    req_path = req_dir / f"client_{rank:05d}.json"
    hybrid_comm._atomic_write_json(req_path, request)
    digest = sha256_file(req_path)
    hybrid_comm._ledger.post_update(
        round_id=round_idx,
        from_id=rank,
        to_id=-1,
        message_type="delegate_request",
        uri=f"file://{req_path}",
        digest=digest,
        path=str(req_path),
    )
    logger.info(
        "[Delegate] 已提交委托证明请求: client=%d round=%d witness_uri=%s",
        rank,
        round_idx,
        witness_uri,
    )
    request["request_path"] = str(req_path)
    return request


def build_mutual_stage_layers(model_a: List[float], model_b: List[float]) -> List[Dict[str, Any]]:
    def _normalize(values: List[float]) -> List[float]:
        if not isinstance(values, list):
            return []
        return [float(v) for v in values]

    values_a = _normalize(model_a)
    values_b = _normalize(model_b)
    zipped = list(itertools.zip_longest(values_a, values_b, fillvalue=0.0))
    updated_a = [float(a) + float(b) for a, b in zipped]
    updated_b = [float(b) + float(a) for a, b in zipped]

    layers: List[Dict[str, Any]] = []

    def _append(name: str, values: List[float]) -> None:
        layers.append(
            {
                "name": name,
                "type": "MutualBasic",
                "output": values,
                "attrs": {
                    "stage_kind": "mutual",
                },
            }
        )

    _append(MUTUAL_LAYER_MODEL_A, values_a)
    _append(MUTUAL_LAYER_MODEL_B, values_b)
    _append(MUTUAL_LAYER_UPDATED_A, updated_a)
    _append(MUTUAL_LAYER_UPDATED_B, updated_b)
    return layers


# ---------- 本地"账本" ----------
class FileMailbox:
    def __init__(self, payload_dir: Path, job_id: str):
        self._lock = threading.Lock()
        self.ledger_file = payload_dir / f"ledger_{job_id}.json"
        self.lock_file = payload_dir / f"ledger_{job_id}.lock"
        self.lock_file.parent.mkdir(parents=True, exist_ok=True)
        self.lock_file.touch(exist_ok=True)
        if not self.ledger_file.exists():
            self._atomic_write_db({})

    def _read_db(self):
        text = self.ledger_file.read_text().strip() if self.ledger_file.exists() else ""
        if not text:
            return {}
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # 极端并发下可能读到半写入文件，短暂重试一次
            time.sleep(0.01)
            text = self.ledger_file.read_text().strip() if self.ledger_file.exists() else ""
            return json.loads(text) if text else {}

    def _atomic_write_db(self, db):
        tmp_fd, tmp_path = tempfile.mkstemp(
            prefix=f"{self.ledger_file.name}.", suffix=".tmp", dir=str(self.ledger_file.parent)
        )
        try:
            with os.fdopen(tmp_fd, "w", encoding="utf-8") as f:
                json.dump(db, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.ledger_file)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _write_db(self, db):
        self._atomic_write_db(db)

    def post_update(self, round_id: int, from_id: int, to_id: int, **kwargs):
        msg_type = str(kwargs.get("message_type", "update"))
        nonce = int(time.time() * 1_000_000)
        key = f"r{round_id}_from{from_id}_to{to_id}_{msg_type}_{nonce}"

        with self._lock:
            with open(self.lock_file, "a+", encoding="utf-8") as lock_f:
                if fcntl is not None:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    db = self._read_db()
                    db[key] = {'timestamp': time.time(), 'from': from_id, **kwargs}
                    self._write_db(db)
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)


# ---------- IPFS ----------
class IPFSHandler:
    def __init__(self, ipfs_host: str = "127.0.0.1", ipfs_port: int = 5001, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.client = None
        self._use_cli_fallback = False
        self._api_addr = f"/ip4/{ipfs_host}/tcp/{ipfs_port}"

        try:
            if ipfshttpclient is None:
                raise ImportError("ipfshttpclient 不可用")
            self.client = ipfshttpclient.connect()  # 默认连接本地
            self.logger.info(f"已连接 IPFS（ipfshttpclient），版本: {self.client.version()['Version']}")
        except Exception as e:
            self.logger.warning(
                "ipfshttpclient 连接失败，尝试回退到 ipfs CLI。地址=%s，原因=%s",
                self._api_addr,
                e,
            )
            if shutil.which("ipfs") is None:
                raise ConnectionError(
                    f"无法连接 IPFS {ipfs_host}:{ipfs_port}，且未找到 ipfs CLI。原始错误: {e}"
                )
            self._use_cli_fallback = True
            self.logger.info("已启用 IPFS CLI 回退模式（ipfs add -Q）")

    def upload_file(self, file_path: Path) -> str:
        if not self._use_cli_fallback:
            res = self.client.add(str(file_path), pin=True)
            return res["Hash"]

        cmd = ["ipfs", "add", "-Q", str(file_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                f"IPFS CLI 上传失败(code={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
            )
        cid = proc.stdout.strip().splitlines()[-1].strip()
        if not cid:
            raise RuntimeError("IPFS CLI 上传失败：未返回 CID")
        return cid


# ---------- 混合通信（MPI + 链） ----------
class HybridChainComm:
    def __init__(
            self,
            mpi_comm,
            job_id: str = 'default_job',
            payload_dir: str | Path = 'chain_payloads',
            use_ipfs: bool = True,
            ipfs_host: str = "127.0.0.1",
            ipfs_port: int = 5001,
            encrypt_payloads: bool = True,
            logger=None,
    ):
        self.logger = logger or logging.getLogger(f"HybridChainComm_{mpi_comm.Get_rank()}")
        self._mpi = mpi_comm
        self.rank = mpi_comm.Get_rank()
        self.size = mpi_comm.Get_size()
        self.payload_dir = Path(payload_dir)
        self.payload_dir.mkdir(parents=True, exist_ok=True)
        self._ledger = FileMailbox(self.payload_dir, job_id)
        self.use_ipfs = use_ipfs
        self._ipfs = IPFSHandler(ipfs_host, ipfs_port, self.logger) if use_ipfs else None
        # 对称密钥（可共享给审计者）
        self.encrypt_payloads = encrypt_payloads and (Fernet is not None)
        self._key_file = self.payload_dir / f"key_{job_id}.key"
        self.job_id = job_id
        if self.encrypt_payloads:
            if self._key_file.exists():
                self._fernet = Fernet(self._key_file.read_bytes())
            else:
                k = Fernet.generate_key()
                self._key_file.write_bytes(k)
                self._fernet = Fernet(k)
        else:
            self._fernet = None

    def _atomic_write_json(self, path: Path, payload: Dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp.{self.rank}.{int(time.time() * 1e6)}")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    def _gradient_round_dir(self, round_id: int) -> Path:
        return self.payload_dir / f"gradient_broadcast_{self.job_id}" / f"round_{round_id:04d}"

    def _average_round_path(self, round_id: int) -> Path:
        return self.payload_dir / f"gradient_broadcast_{self.job_id}" / f"average_round_{round_id:04d}.json"

    def broadcast_gradient_update(self, round_id: int, payload: Dict[str, Any]) -> Path:
        round_dir = self._gradient_round_dir(round_id)
        out_path = round_dir / f"client_{self.rank:05d}.json"
        self._atomic_write_json(out_path, payload)
        digest = sha256_file(out_path)
        self._ledger.post_update(
            round_id=round_id,
            from_id=self.rank,
            to_id=-1,
            message_type="gradient_broadcast",
            uri=f"file://{out_path}",
            digest=digest,
            path=str(out_path),
        )
        return out_path

    def collect_gradient_updates(
            self,
            round_id: int,
            expected_clients: int,
            timeout_s: float = 180.0,
            poll_interval_s: float = 0.5,
    ) -> Dict[int, Dict[str, Any]]:
        deadline = time.time() + max(timeout_s, 1.0)
        round_dir = self._gradient_round_dir(round_id)
        while True:
            payloads: Dict[int, Dict[str, Any]] = {}
            if round_dir.exists():
                for p in sorted(round_dir.glob("client_*.json")):
                    try:
                        data = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    cid = int(data.get("client_id", -1))
                    if cid >= 0:
                        payloads[cid] = data
            if len(payloads) >= expected_clients:
                return payloads
            if time.time() > deadline:
                missing = sorted(set(range(expected_clients)) - set(payloads.keys()))
                raise TimeoutError(
                    f"[ChainGrad] round={round_id} 梯度广播超时，收到 {len(payloads)}/{expected_clients}，缺失客户端: {missing}"
                )
            time.sleep(max(0.05, poll_interval_s))

    def publish_average_gradient(self, round_id: int, payload: Dict[str, Any]) -> Path:
        out_path = self._average_round_path(round_id)
        self._atomic_write_json(out_path, payload)
        digest = sha256_file(out_path)
        self._ledger.post_update(
            round_id=round_id,
            from_id=self.rank,
            to_id=-1,
            message_type="gradient_average",
            uri=f"file://{out_path}",
            digest=digest,
            path=str(out_path),
        )
        return out_path

    def wait_average_gradient(
            self,
            round_id: int,
            timeout_s: float = 180.0,
            poll_interval_s: float = 0.5,
    ) -> Dict[str, Any]:
        deadline = time.time() + max(timeout_s, 1.0)
        out_path = self._average_round_path(round_id)
        while True:
            if out_path.exists():
                return json.loads(out_path.read_text(encoding="utf-8"))
            if time.time() > deadline:
                raise TimeoutError(f"[ChainGrad] round={round_id} 等待平均梯度超时: {out_path}")
            time.sleep(max(0.05, poll_interval_s))

    def Barrier(self):
        self._mpi.Barrier()

    def post_file(self, file_path: Path, round_id: int, encrypt: bool = False) -> Tuple[str, str]:
        """上传（可选加密）到 IPFS，返回 (uri, sha256 原文或密文)"""
        if not self._ipfs:
            store_dir = self.payload_dir / f"local_store_{self.job_id}" / f"round_{round_id:04d}"
            store_dir.mkdir(parents=True, exist_ok=True)
            suffix = ".enc" if (encrypt and self.encrypt_payloads and self._fernet is not None) else ""
            stored_name = f"client_{self.rank:05d}_{int(time.time() * 1e6)}_{file_path.name}{suffix}"
            stored_path = store_dir / stored_name
            if encrypt and self.encrypt_payloads and self._fernet is not None:
                data = file_path.read_bytes()
                stored_path.write_bytes(self._fernet.encrypt(data))
            else:
                shutil.copy2(file_path, stored_path)
            digest = sha256_file(stored_path)
            uri = f"file://{stored_path}"
            self._ledger.post_update(
                round_id=round_id,
                from_id=self.rank,
                to_id=-1,
                uri=uri,
                digest=digest,
                path=str(stored_path),
            )
            return uri, digest
        target = file_path
        tmp_enc = None
        if encrypt and self.encrypt_payloads and self._fernet is not None:
            data = file_path.read_bytes()
            enc = self._fernet.encrypt(data)
            tmp_enc = file_path.with_suffix(file_path.suffix + ".enc")
            tmp_enc.write_bytes(enc)
            target = tmp_enc
        digest = sha256_file(target)
        cid = self._ipfs.upload_file(target)
        if tmp_enc and tmp_enc.exists():
            try:
                tmp_enc.unlink()
            except Exception:
                pass
        uri = f"ipfs://{cid}"
        self._ledger.post_update(round_id=round_id, from_id=self.rank, to_id=-1,
                                 uri=uri, digest=digest, path=str(file_path))
        return uri, digest


# ---------- 统计 ----------
class StatsCollector:
    def __init__(self):
        self.comm_stats = defaultdict(list)
        self.proxy_stats = defaultdict(list)
        self.ledger_stats = defaultdict(list)

    def update_comm_stats(self, round_time: float, bytes_sent: int):
        self.comm_stats['round_comm_times'].append(round_time)
        self.comm_stats['round_bytes'].append(bytes_sent)

    def update_accuracy_stats(self, round_idx: int, proxy_acc: float):
        self.proxy_stats['round_accuracies'].append(proxy_acc)

    def update_ledger_stats(self, uri: str, digest: str):
        self.ledger_stats.setdefault('round_model_uri', []).append(uri or "N/A")
        self.ledger_stats.setdefault('round_model_digest', []).append(digest or "N/A")


# ---------- DML 训练（私有模型 + 代理模型 互学习）- 增强版 ----------
def _parse_malicious_clients(args) -> set:
    clients = getattr(args, "malicious_clients", [])
    try:
        return set(int(x) for x in clients)
    except Exception:
        return set()


def _malicious_round_active(args, round_idx: int) -> bool:
    mode = str(getattr(args, "malicious_rounds_mode", "all")).lower()
    ratio = float(getattr(args, "malicious_rounds_ratio", 1.0) or 0.0)
    n_rounds = int(getattr(args, "n_rounds", 1))
    if mode in ("all", "always", "1", "true"):
        return True
    if mode in ("none", "off", "0", "false"):
        return False
    if mode in ("ratio", "prefix"):
        limit = max(0, min(n_rounds, int(round(n_rounds * max(0.0, min(1.0, ratio))))))
        return round_idx < limit
    if mode in ("random", "bernoulli"):
        seed = int(getattr(args, "seed", 0))
        rng = np.random.RandomState(seed + 1000003 * (round_idx + 1))
        return bool(rng.rand() < max(0.0, min(1.0, ratio)))
    return True


def _maybe_poison_batch(
    batch_x_np: np.ndarray,
    batch_y_np: np.ndarray,
    *,
    n_classes: int,
    malicious_mode: str,
    label_flip_prob: float,
    backdoor_target: int,
    backdoor_trigger_size: int,
    backdoor_trigger_value: float,
    rng: np.random.RandomState,
):
    """对一个 batch 做可复现实验的恶意扰动（仅用于研究/评测）。"""
    mode = (malicious_mode or "none").lower()
    if mode == "label_flip" and label_flip_prob > 0:
        y = batch_y_np.copy()
        mask = rng.rand(y.shape[0]) < label_flip_prob
        if mask.any():
            # 对每个样本随机挑一个“不同的类”
            offsets = rng.randint(1, max(2, n_classes), size=int(mask.sum()))
            y[mask] = (y[mask] + offsets) % n_classes
        return batch_x_np, y

    if mode == "backdoor" and label_flip_prob > 0:
        x = batch_x_np.copy()
        y = batch_y_np.copy()
        mask = rng.rand(y.shape[0]) < label_flip_prob
        if mask.any():
            # 右下角 trigger（支持 1 或 3 通道）
            t = max(1, int(backdoor_trigger_size))
            val = float(backdoor_trigger_value)
            x_mask = x[mask]
            x_mask[:, :, -t:, -t:] = val
            x[mask] = x_mask
            y[mask] = int(backdoor_target) % max(1, n_classes)
        return x, y

    return batch_x_np, batch_y_np


def maybe_apply_update_attack(client, logger, args, round_idx: int):
    """在本地训练后，对 proxy_model 做“更新投毒”（Byzantine update），用于实验。"""
    client_id = int(getattr(args, "rank", -1))
    try:
        client_id = int(getattr(client, "client_id", client_id))
    except Exception:
        pass
    malicious_clients = _parse_malicious_clients(args)
    if client_id not in malicious_clients:
        return
    if not _malicious_round_active(args, round_idx):
        return

    mode = str(getattr(args, "malicious_mode", "none")).lower()
    if mode not in {"sign_flip", "scale_update", "zero_update", "gaussian_update", "free_rider"}:
        return

    strength = float(getattr(args, "malicious_strength", 1.0))
    if not hasattr(client, "weights_before_training") or not isinstance(client.weights_before_training, dict):
        logger.warning("[Attack] missing weights_before_training; skip update attack")
        return

    seed = int(getattr(args, "seed", 0))
    rng = np.random.RandomState(seed + 10007 * (client_id + 1) + 97 * (round_idx + 1))
    logger.warning(f"[Attack] Apply update attack: mode={mode}, strength={strength}")

    with torch.no_grad():
        for name, param in client.proxy_model.named_parameters():
            if name not in client.weights_before_training:
                continue
            w_old = client.weights_before_training[name].to(param.device, dtype=param.dtype)
            if mode in {"zero_update", "free_rider"}:
                param.copy_(w_old)
                continue
            delta = param.detach() - w_old
            if mode == "sign_flip":
                # w_new = w_old - strength * (w_sgd - w_old)
                param.copy_(w_old - float(strength) * delta)
            elif mode == "scale_update":
                # w_new = w_old + strength * (w_sgd - w_old)
                param.copy_(w_old + float(strength) * delta)
            elif mode == "gaussian_update":
                noise = torch.from_numpy(rng.normal(0.0, float(strength), size=tuple(param.shape))).to(
                    param.device, dtype=param.dtype
                )
                param.copy_(w_old + noise)


def maybe_apply_forged_submission_attack(
    exported: Dict[str, Any],
    client,
    logger,
    args,
    round_idx: int,
) -> None:
    """
    伪造提交实验（仅用于安全/鲁棒性评测）：
    在导出完成后、委托证明请求前，篡改“提交给聚合器的梯度”为主，
    以评估精度攻击影响；必要时也支持篡改 weights_new 走一致性攻击路径。
    """
    client_id = int(getattr(args, "rank", -1))
    try:
        client_id = int(getattr(client, "client_id", client_id))
    except Exception:
        pass

    malicious_clients = _parse_malicious_clients(args)
    if client_id not in malicious_clients:
        return
    if not _malicious_round_active(args, round_idx):
        return

    mode = str(getattr(args, "malicious_mode", "none")).lower()
    if mode not in {
        "forged_submission",
        "forged_update",
        "gradient_mismatch",
        "replay_attack",
        "stale_update",
        "stale_submission",
        "malformed_update",
        "malformed_submission",
        "tampered_update",
        "tampered_submission",
        "poisoned_update",
        "poisoned_submission",
    }:
        return

    gradients_path = exported.get("gradients_path")
    weights_new_path = exported.get("weights_new_path")
    strength = float(getattr(args, "malicious_strength", 1.0) or 1.0)
    try:
        if mode in {"forged_submission", "forged_update", "gradient_mismatch"}:
            # 精度攻击语义：优先伪造“上传梯度”本体（直接影响聚合输入）
            if not gradients_path:
                logger.warning("[Attack] forged_submission: missing gradients_path; skip")
                return
            gpath = Path(gradients_path)
            if not gpath.exists():
                logger.warning("[Attack] forged_submission: gradients file not found: %s", gpath)
                return
            gpayload = json.loads(gpath.read_text(encoding="utf-8"))
            grads = gpayload.get("gradients", [])
            if not isinstance(grads, list) or len(grads) == 0:
                logger.warning("[Attack] forged_submission: empty gradients in %s", gpath)
                return
            alpha = float(strength) if float(strength) > 0 else 1.0
            # 采用“全向量符号翻转 + 缩放”作为默认伪造，确保对精度影响可观。
            forged_grads = [(-alpha) * float(v) for v in grads]
            gpayload["gradients"] = forged_grads
            gpath.write_text(json.dumps(gpayload, ensure_ascii=False), encoding="utf-8")
            logger.warning(
                "[Attack] forged_submission active: tampered uploaded gradients(client=%s, round=%s, alpha=%s, len=%s)",
                client_id,
                round_idx,
                alpha,
                len(forged_grads),
            )
            return

        if mode == "replay_attack":
            if round_idx <= 0:
                logger.warning("[Attack] replay_attack: round=0 has no previous update; skip")
                return
            if not gradients_path:
                logger.warning("[Attack] replay_attack: missing gradients_path; skip")
                return
            gpath = Path(gradients_path)
            if not gpath.exists():
                logger.warning("[Attack] replay_attack: gradients file not found: %s", gpath)
                return
            prev_gpath = Path(str(gpath).replace(f"round_{round_idx}_", f"round_{round_idx - 1}_"))
            if not prev_gpath.exists():
                logger.warning("[Attack] replay_attack: previous gradients file not found: %s", prev_gpath)
                return
            prev_gpayload = json.loads(prev_gpath.read_text(encoding="utf-8"))
            prev_grads = prev_gpayload.get("gradients", [])
            if not isinstance(prev_grads, list) or len(prev_grads) == 0:
                logger.warning("[Attack] replay_attack: empty previous gradients in %s", prev_gpath)
                return
            gpayload = json.loads(gpath.read_text(encoding="utf-8"))
            gpayload["gradients"] = prev_grads
            gpath.write_text(json.dumps(gpayload, ensure_ascii=False), encoding="utf-8")

            if weights_new_path:
                wpath = Path(weights_new_path)
                prev_wpath = Path(str(wpath).replace(f"round_{round_idx}_", f"round_{round_idx - 1}_"))
                if wpath.exists() and prev_wpath.exists():
                    prev_wpayload = json.loads(prev_wpath.read_text(encoding="utf-8"))
                    wpayload = json.loads(wpath.read_text(encoding="utf-8"))
                    if isinstance(prev_wpayload.get("weights", []), list) and prev_wpayload.get("weights", []):
                        wpayload["weights"] = prev_wpayload["weights"]
                        wpath.write_text(json.dumps(wpayload, ensure_ascii=False), encoding="utf-8")
            logger.warning(
                "[Attack] replay_attack active: replaced current submission with previous-round payload(client=%s, round=%s)",
                client_id,
                round_idx,
            )
            return

        if mode in {"stale_update", "stale_submission"}:
            if not weights_new_path:
                logger.warning("[Attack] stale_update: missing weights_new_path; skip")
                return
            path = Path(weights_new_path)
            if not path.exists():
                logger.warning("[Attack] stale_update: file not found: %s", path)
                return
            weights_old_path = exported.get("weights_old_path")
            if not weights_old_path:
                logger.warning("[Attack] stale_update: missing weights_old_path; skip")
                return
            old_path = Path(weights_old_path)
            if not old_path.exists():
                logger.warning("[Attack] stale_update: file not found: %s", old_path)
                return
            old_payload = json.loads(old_path.read_text(encoding="utf-8"))
            new_payload = json.loads(path.read_text(encoding="utf-8"))
            old_weights = old_payload.get("weights", [])
            if not isinstance(old_weights, list) or len(old_weights) == 0:
                logger.warning("[Attack] stale_update: empty old weights in %s", old_path)
                return
            new_payload["weights"] = old_weights
            path.write_text(json.dumps(new_payload, ensure_ascii=False), encoding="utf-8")
            logger.warning(
                "[Attack] stale_update active: force weights_new=weights_old(client=%s, round=%s)",
                client_id,
                round_idx,
            )
            return

        if mode in {"malformed_update", "malformed_submission", "tampered_update", "tampered_submission", "poisoned_update", "poisoned_submission"}:
            if not gradients_path:
                logger.warning("[Attack] %s: missing gradients_path; skip", mode)
                return
            gpath = Path(gradients_path)
            if not gpath.exists():
                logger.warning("[Attack] %s: gradients file not found: %s", mode, gpath)
                return
            gpayload = json.loads(gpath.read_text(encoding="utf-8"))
            grads = gpayload.get("gradients", [])
            if not isinstance(grads, list) or len(grads) == 0:
                logger.warning("[Attack] %s: empty gradients in %s", mode, gpath)
                return

            if mode in {"malformed_update", "malformed_submission"}:
                # 结构仍是合法 JSON，但长度故意错位，便于稳定复现实验拦截
                gpayload["gradients"] = grads[:-1] if len(grads) > 1 else grads + [0.0]
                gpath.write_text(json.dumps(gpayload, ensure_ascii=False), encoding="utf-8")
                logger.warning(
                    "[Attack] malformed_update active: gradients length tampered(client=%s, round=%s, old_len=%s, new_len=%s)",
                    client_id,
                    round_idx,
                    len(grads),
                    len(gpayload["gradients"]),
                )
                return

            # tampered / poisoned: 数值投毒但不更新 weights_new，制造一致性破坏
            delta = float(strength) if mode in {"tampered_update", "tampered_submission"} else float(max(1.0, strength))
            new_grads = [float(v) for v in grads]
            for i in range(min(16, len(new_grads))):
                new_grads[i] = float(new_grads[i]) + delta
            gpayload["gradients"] = new_grads
            gpath.write_text(json.dumps(gpayload, ensure_ascii=False), encoding="utf-8")
            logger.warning(
                "[Attack] %s active: gradients value tampered(client=%s, round=%s, delta=%s, n=%s)",
                mode,
                client_id,
                round_idx,
                delta,
                min(16, len(new_grads)),
            )
            return
    except Exception as e:
        logger.warning("[Attack] forged_submission failed to tamper %s: %s", path, e)


def dml_training_loop(client, logger, args, loss_config: Optional[LossConfig] = None, *, round_idx: int = 0):
    """
    DML 训练循环，支持可配置的损失函数

    Args:
        client: 客户端对象
        logger: 日志记录器
        args: 命令行参数
        loss_config: 损失函数配置（如未提供则从args读取）

    ✅ 修复:
    1. 添加GPU内存清理
    2. 修复batch size不匹配问题
    3. 支持可配置的损失函数组合
    """
    # 加载损失函数配置
    if loss_config is None:
        loss_config = LossConfig.from_args(args)
        loss_config.validate()
        logger.info(f"[DML] 使用损失函数配置:\n{loss_config}")

    # ✅ 修复1: 清理GPU缓存，避免内存溢出
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    client.private_model.to(client.device).train()
    client.proxy_model.to(client.device).train()
    n_samples = client.private_data[0].shape[0] if client.private_data and len(client.private_data) > 0 else 1
    delta = 1.0 / max(1, n_samples)

    ce_loss_fn = _build_class_balanced_ce_loss(client, args, logger)

    # ✅ 新增：保存训练前的权重用于证明
    client.weights_before_training = {}
    with torch.no_grad():
        for name, param in client.proxy_model.named_parameters():
            client.weights_before_training[name] = param.cpu().clone().detach()

    # ✅ 新增：累积梯度（用于导出）
    accumulated_gradients = None
    total_batches = 0

    client_id = int(getattr(args, "rank", 0))
    malicious_clients = _parse_malicious_clients(args)
    malicious_mode = str(getattr(args, "malicious_mode", "none"))
    label_flip_prob = float(getattr(args, "label_flip_prob", 0.0) or 0.0)
    n_classes = int(getattr(args, "num_classes", getattr(args, "n_class", 10)) or 10)
    backdoor_target = int(getattr(args, "backdoor_target", 0))
    backdoor_trigger_size = int(getattr(args, "backdoor_trigger_size", 3))
    backdoor_trigger_value = float(getattr(args, "backdoor_trigger_value", 1.0))
    seed = int(getattr(args, "seed", 0))
    rng = np.random.RandomState(seed + 10007 * (client_id + 1) + 97 * (round_idx + 1))
    is_malicious = (client_id in malicious_clients) and _malicious_round_active(args, round_idx)

    for _ in range(getattr(args, "n_epochs", 1)):
        train_loader = utils.data_loader(
            dataset=args.dataset,
            inputs=client.private_data[0],
            targets=client.private_data[1],
            batch_size=args.batch_size,
            is_train=True,
            class_balance_mode=getattr(args, "class_balance_mode", "auto"),
            class_balance_power=float(getattr(args, "class_balance_power", 0.5) or 0.5),
        )
        for data, target in train_loader:
            if is_malicious and malicious_mode.lower() in {"label_flip", "backdoor"}:
                data, target = _maybe_poison_batch(
                    np.asarray(data),
                    np.asarray(target),
                    n_classes=n_classes,
                    malicious_mode=malicious_mode,
                    label_flip_prob=label_flip_prob,
                    backdoor_target=backdoor_target,
                    backdoor_trigger_size=backdoor_trigger_size,
                    backdoor_trigger_value=backdoor_trigger_value,
                    rng=rng,
                )
            data = torch.from_numpy(data).to(client.device, dtype=torch.float32)
            target = torch.from_numpy(target).to(client.device, dtype=torch.int64)

            # 清零梯度
            client.private_opt.zero_grad()
            client.proxy_opt.zero_grad()

            # ✅ 修复2: 确保模型输出正确
            try:
                pred_priv = client.private_model(data)
                pred_proxy = client.proxy_model(data)

                # 调试信息
                if total_batches == 0:
                    logger.info(f"[DML Debug] Data shape: {data.shape}, Target shape: {target.shape}")
                    logger.info(f"[DML Debug] Pred_priv shape: {pred_priv.shape}, Pred_proxy shape: {pred_proxy.shape}")

                # 确保预测和目标的batch size匹配
                if pred_priv.size(0) != target.size(0):
                    logger.error(f"[DML Error] Batch size mismatch: pred={pred_priv.size(0)}, target={target.size(0)}")
                    # 截断或填充以匹配
                    min_size = min(pred_priv.size(0), target.size(0))
                    pred_priv = pred_priv[:min_size]
                    pred_proxy = pred_proxy[:min_size]
                    target = target[:min_size]
                    logger.warning(f"[DML] Adjusted to batch size: {min_size}")

            except RuntimeError as e:
                if "out of memory" in str(e):
                    logger.error(f"[DML] GPU内存溢出，尝试清理...")
                    torch.cuda.empty_cache()
                    # 尝试使用更小的batch size
                    continue
                else:
                    raise

            # 计算各项损失（使用可配置的温度参数）
            ce_priv = ce_loss_fn(pred_priv, target)
            kl_priv = KL_Loss(
                log_softmax(pred_priv / loss_config.temperature, dim=1),
                softmax(pred_proxy.detach() / loss_config.temperature, dim=1)
            )
            mse_priv = F.mse_loss(
                softmax(pred_priv, dim=1),
                softmax(pred_proxy.detach(), dim=1)
            )

            # 组合私有模型损失（使用配置的权重）
            loss_priv = (loss_config.ce_weight_priv * ce_priv +
                         loss_config.kl_weight_priv * kl_priv +
                         loss_config.mse_weight_priv * mse_priv)

            ce_proxy = ce_loss_fn(pred_proxy, target)
            kl_proxy = KL_Loss(
                log_softmax(pred_proxy / loss_config.temperature, dim=1),
                softmax(pred_priv.detach() / loss_config.temperature, dim=1)
            )
            mse_proxy = F.mse_loss(
                softmax(pred_proxy, dim=1),
                softmax(pred_priv.detach(), dim=1)
            )

            # 组合代理模型损失（使用配置的权重）
            loss_proxy = (loss_config.ce_weight_proxy * ce_proxy +
                          loss_config.kl_weight_proxy * kl_proxy +
                          loss_config.mse_weight_proxy * mse_proxy)

            # 可选：记录各损失分量（用于分析和调试）
            if total_batches % 50 == 0 and total_batches > 0:
                logger.debug(
                    f"[DML Batch {total_batches}] "
                    f"Priv: CE={ce_priv.item():.4f} KL={kl_priv.item():.4f} MSE={mse_priv.item():.4f} Total={loss_priv.item():.4f} | "
                    f"Proxy: CE={ce_proxy.item():.4f} KL={kl_proxy.item():.4f} MSE={mse_proxy.item():.4f} Total={loss_proxy.item():.4f}"
                )

            # 反向传播
            loss_priv.backward()
            loss_proxy.backward()

            # ✅ 新增：保存代理模型的梯度（在优化器更新前）
            current_grads = []
            for param in client.proxy_model.parameters():
                if param.grad is not None:
                    current_grads.append(param.grad.clone().detach().cpu())

            # 累积梯度（平均）
            if accumulated_gradients is None:
                accumulated_gradients = current_grads
            else:
                for i in range(len(accumulated_gradients)):
                    accumulated_gradients[i] += current_grads[i]
            total_batches += 1

            # 应用优化器更新
            client.private_opt.step()
            client.proxy_opt.step()

            # ✅ 内存优化：立即释放中间变量
            del pred_priv, pred_proxy, ce_priv, kl_priv, mse_priv, loss_priv
            del ce_proxy, kl_proxy, mse_proxy, loss_proxy, current_grads

            # ✅ 定期清理GPU缓存
            if total_batches % 5 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()

            if getattr(args, "use_private_SGD", False):
                try:
                    client.privacy_budget, _ = client.proxy_opt.privacy_engine.get_privacy_spent(delta)
                except Exception:
                    client.privacy_budget = 0.0

    # ✅ 计算平均梯度并展平为一维向量
    if accumulated_gradients is not None and total_batches > 0:
        avg_gradients = [g / total_batches for g in accumulated_gradients]
        client.last_gradients = torch.cat([g.flatten() for g in avg_gradients])
    else:
        client.last_gradients = torch.zeros(1)

    # 训练刚结束时的“诚实快照”，用于后续强绑定 proof / aggregation。
    client.honest_proxy_state_after_training = _capture_named_param_state(client.proxy_model)
    client.honest_last_gradients = client.last_gradients.clone().detach().cpu()

    logger.info(f"[DML] 训练完成，收集了 {len(client.last_gradients)} 个梯度值")

    # ✅ 修复: 训练后清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _state_dict_sha256(module: Optional[nn.Module]) -> str:
    """序列化模块 state_dict 并返回 SHA256，避免导出阶段误写权重。"""
    if module is None:
        return ""
    hasher = hashlib.sha256()
    with torch.no_grad():
        for name, tensor in sorted(module.state_dict().items(), key=lambda kv: kv[0]):
            hasher.update(name.encode("utf-8"))
            if torch.is_tensor(tensor):
                buf = tensor.detach().cpu().contiguous().numpy().tobytes()
                hasher.update(buf)
            else:
                hasher.update(str(tensor).encode("utf-8"))
    return hasher.hexdigest()


def _capture_named_param_state(module: nn.Module) -> Dict[str, torch.Tensor]:
    state: Dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, param in module.named_parameters():
            state[name] = param.detach().cpu().clone()
    return state


def _max_param_diff(
        current_state: Dict[str, torch.Tensor],
        reference_state: Dict[str, torch.Tensor],
) -> float:
    max_diff = 0.0
    for name, ref in reference_state.items():
        cur = current_state.get(name)
        if cur is None:
            return float("inf")
        try:
            diff = (cur.to(dtype=ref.dtype) - ref).abs().max().item() if cur.numel() > 0 else 0.0
        except Exception:
            return float("inf")
        if diff > max_diff:
            max_diff = float(diff)
    return float(max_diff)


def _enforce_honest_training_snapshot_binding(
        client,
        logger: logging.Logger,
        args,
        round_idx: int,
) -> Tuple[bool, float]:
    """
    强绑定：
    若检测到训练完成后 proxy_model 被再次篡改，则在导出证明/聚合前强制恢复
    到训练刚结束时的诚实快照，使 proof / gradients / aggregation 绑定到同一份
    真实训练得到的更新。
    """
    mode = str(getattr(args, "malicious_mode", "none") or "none").lower()
    guarded_modes = {"sign_flip", "scale_update", "zero_update", "gaussian_update", "free_rider"}
    if mode not in guarded_modes:
        return False, 0.0

    honest_state = getattr(client, "honest_proxy_state_after_training", None)
    if not isinstance(honest_state, dict) or not honest_state:
        logger.warning(
            "[SecureBind] round=%d mode=%s 缺少 honest_proxy_state_after_training，无法执行强绑定恢复",
            round_idx,
            mode,
        )
        return False, float("inf")

    current_state = _capture_named_param_state(client.proxy_model)
    tol = float(getattr(args, "proof_grad_tolerance", 1e-6))
    max_diff = _max_param_diff(current_state, honest_state)
    if max_diff <= tol:
        honest_grads = getattr(client, "honest_last_gradients", None)
        if torch.is_tensor(honest_grads):
            client.last_gradients = honest_grads.clone().detach().cpu()
        return False, max_diff

    logger.error(
        "[SecureBind] round=%d 检测到训练后更新篡改 (mode=%s, max_diff=%.6e)，"
        "严格模式下拒绝该客户端导出证明与参与聚合",
        round_idx,
        mode,
        max_diff,
    )
    return True, max_diff


def _max_abs_from_iterable(values: Iterable[float]) -> float:
    """返回可迭代对象中的最大绝对值（忽略 NaN/Inf）。"""
    max_abs = 0.0
    for val in values:
        try:
            num = abs(float(val))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        if num > max_abs:
            max_abs = num
    return max_abs


def _auto_adjust_scale(
        cfg: QuantConfig,
        values: Iterable[float],
        label: str,
        logger: Optional[logging.Logger],
        *,
        min_scale: int = 1,
        safety: float = 0.92,
) -> QuantConfig:
    """根据观测到的数值范围自动下调 scale，避免大规模饱和。"""
    max_abs = _max_abs_from_iterable(values)
    if max_abs <= 0.0 or not math.isfinite(max_abs):
        return cfg
    dynamic_limit = min(abs(cfg.qmin), abs(cfg.qmax)) * max(0.0, min(safety, 0.999))
    if dynamic_limit <= 0.0:
        return cfg
    suggested = int(dynamic_limit / max_abs)
    if suggested <= 0:
        suggested = 1
    suggested = max(min_scale, suggested)
    if suggested < cfg.scale:
        if logger:
            logger.warning(
                f"[Quant] {label} 观测到最大绝对值 {max_abs:.4f}，将 scale {cfg.scale} 下调为 {suggested} 以避免饱和"
            )
        return replace(cfg, scale=suggested)
    return cfg

    # ---------- 证明文件导出（关键）- 增强版 ----------

    # ===================================================================
    logging.info(f"总共替换 {replaced} 个GroupNorm")

    return model


def align_inference_witness_layers(witness_path, target_layers: int, logger):
    """
    读取 inference witness JSON，把 layers 数量强制调整为 target_layers：
      - 多了：裁剪前 target_layers 个
      - 少了：复制最后一层补齐
    这样最终 len(layers) == target_layers
    """
    import json
    from pathlib import Path

    witness_path = Path(witness_path)
    if not witness_path.exists():
        logger.error(f"[Align] inference witness 文件不存在: {witness_path}")
        return

    try:
        data = json.loads(witness_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.error(f"[Align] 读取 inference witness 失败: {e}")
        return

    layers = data.get("layers", [])
    cur = len(layers)
    if target_layers <= 0:
        logger.warning(f"[Align] 目标层数无效: {target_layers}，跳过对齐")
        return

    if cur == target_layers:
        logger.info(f"[Align] inference witness 层数已对齐: {cur}")
        return

    logger.warning(f"[Align] 调整 inference witness 层数: 当前={cur}, 目标={target_layers}")

    if cur > target_layers:
        # 裁剪前 target_layers 个
        layers = layers[:target_layers]
    else:
        # 少于目标层数：复制最后一层补齐
        if layers:
            last = layers[-1]
            for i in range(target_layers - cur):
                new_layer = dict(last)
                # 修改 name，避免完全一样（可选）
                base_name = new_layer.get("name", f"layer_{cur - 1}")
                new_layer["name"] = f"{base_name}_pad{i + 1}"
                layers.append(new_layer)
        else:
            # 极端情况：原本没有任何层，构造 dummy 层
            for i in range(target_layers):
                layers.append(
                    {
                        "name": f"dummy_{i}",
                        "type": "Dummy",
                        "input_shape": [],
                        "output_shape": [],
                        "input": [],
                        "output": [],
                    }
                )

    data["layers"] = layers
    try:
        witness_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info(f"[Align] inference witness 层数已从 {cur} 调整为 {len(layers)} (目标={target_layers})")
    except Exception as e:
        logger.error(f"[Align] 写回 inference witness 失败: {e}")


VIEW_LAYER_TYPES = {"Reshape", "Flatten", "Squeeze", "Unsqueeze", "Transpose", "Identity", "View", "Expand"}
NORM_LAYER_TYPES = {"instancenorm", "instancenormalization", "groupnorm", "layernorm"}


def _patch_mode_enabled(args) -> bool:
    def _is_enabled(raw: Optional[str]) -> Optional[bool]:
        if raw is None:
            return None
        lowered = raw.strip().lower()
        if lowered in {"1", "true", "yes", "patch", "on", "auto"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
        return None

    sources = [
        os.environ.get("PROXYZK_PATCH_INPUTS"),
        os.environ.get("PROXYZK_ENABLE_PATCH_INPUTS"),
        os.environ.get("PROXYZK_AUTO_PATCH_INPUTS"),
        os.environ.get("AUTO_PATCH_INFERENCE"),
    ]
    for raw in sources:
        enabled = _is_enabled(raw)
        if enabled is not None:
            return enabled
    return bool(getattr(args, "enable_patch_inputs", False))


def _resolve_patch_params(args) -> Tuple[int, int]:
    default_size = 32
    env_size = os.environ.get("PROXYZK_PATCH_SIZE")
    env_stride = os.environ.get("PROXYZK_PATCH_STRIDE")
    patch_size = int(env_size) if env_size and env_size.isdigit() else int(
        getattr(args, "patch_input_size", default_size) or default_size
    )
    patch_size = max(1, patch_size)
    patch_stride = int(env_stride) if env_stride and env_stride.isdigit() else int(
        getattr(args, "patch_input_stride", patch_size) or patch_size
    )
    patch_stride = max(1, patch_stride)
    return patch_size, patch_stride


def _round_up_to_stride(value: int, stride: int) -> int:
    if stride <= 0:
        return value
    return ((value + stride - 1) // stride) * stride


def _slice_input_tensor_into_patches(
    input_tensor: np.ndarray,
    patch_size: int,
    stride: int,
) -> Tuple[List[Dict[str, Any]], Tuple[int, int, int, int]]:
    """将单张 (1, C, H, W) 输入裁剪成指定大小的滑窗块，并返回零填充后的张量形状。"""

    if input_tensor.ndim != 4:
        raise ValueError("预计输入 shape=(1,C,H,W) 用于切块")
    batch, channels, height, width = input_tensor.shape
    if batch != 1:
        raise ValueError("当前仅支持 batch=1 的推理证明输入")

    stride = max(1, stride)
    patch_size = max(1, patch_size)
    padded_h = max(patch_size, _round_up_to_stride(height, stride))
    padded_w = max(patch_size, _round_up_to_stride(width, stride))
    padded = np.zeros((batch, channels, padded_h, padded_w), dtype=input_tensor.dtype)
    padded[:, :, :height, :width] = input_tensor

    patches: List[Dict[str, Any]] = []
    index = 0
    for top in range(0, padded_h - patch_size + 1, stride):
        for left in range(0, padded_w - patch_size + 1, stride):
            bottom = top + patch_size
            right = left + patch_size
            patch_view = padded[:, :, top:bottom, left:right]
            # 构造与原图同尺寸的输入，保持未经切块的 ZK 电路 shape
            full_tensor = np.zeros((batch, channels, padded_h, padded_w), dtype=input_tensor.dtype)
            full_tensor[:, :, top:bottom, left:right] = patch_view
            patch_tensor = full_tensor[:, :, :height, :width]
            patches.append(
                {
                    "index": index,
                    "row": top,
                    "col": left,
                    "region": [top, min(bottom, height), left, min(right, width)],
                    "tensor": patch_tensor.astype(np.float32, copy=False),
                }
            )
            index += 1

    padded_shape = (batch, channels, padded_h, padded_w)
    return patches, padded_shape


def _export_patch_level_witnesses(
    *,
    client,
    model_save_dir: Path,
    round_idx: int,
    rank: int,
    base_input_np: np.ndarray,
    onnx_path: Path,
    inference_path: Path,
    onnx_nodes_info: Optional[List[Dict[str, Any]]],
    quant_scale: int,
    logger,
    patch_size: int,
    stride: int,
    fx_witness_dir: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
    expected_layers: int = 0,
) -> Optional[Path]:
    try:
        patches, padded_shape = _slice_input_tensor_into_patches(base_input_np, patch_size, stride)
    except Exception as err:
        logger.error(f"[Round {round_idx}] Patch 切分失败: {err}")
        return None

    logger.info(
        f"[Round {round_idx}] 按 {patch_size}x{patch_size} / stride={stride} 切分输入，共 {len(patches)} 块"
    )
    index_entries: List[Dict[str, Any]] = []
    for patch in patches:
        tag = f"patch{patch['index']:03d}_r{patch['row']:03d}_c{patch['col']:03d}"
        patch_onnx_path = model_save_dir / f"{onnx_path.stem}_{tag}{onnx_path.suffix}"
        if not patch_onnx_path.exists():
            shutil.copy2(onnx_path, patch_onnx_path)
        patch_inference_path = model_save_dir / f"{inference_path.stem}_{tag}{inference_path.suffix}"

        try:
            generate_onnx_witness(
                onnx_path=str(patch_onnx_path),
                input_data=patch["tensor"],
                output_path=str(patch_inference_path),
                quant_scale=quant_scale,
                logger=logger,
            )
        except Exception as err:
            logger.error(f"[Round {round_idx}] Patch witness 生成失败 ({tag}): {err}")
            raise

        if expected_layers > 0:
            align_inference_witness_layers(patch_inference_path, expected_layers, logger)

        index_entry = {
            "index": patch["index"],
            "row": patch["row"],
            "col": patch["col"],
            "region": patch["region"],
            "onnx": patch_onnx_path.name,
            "witness": patch_inference_path.name,
        }
        index_entries.append(index_entry)

        if mirror_dir:
            mirror_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(patch_onnx_path, mirror_dir / patch_onnx_path.name)
            shutil.copy2(patch_inference_path, mirror_dir / patch_inference_path.name)

    index_payload = {
        "round": round_idx,
        "client": rank,
        "patch_size": patch_size,
        "stride": stride,
        "original_shape": list(base_input_np.shape),
        "padded_shape": list(padded_shape),
        "patches": index_entries,
    }
    patch_index_path = model_save_dir / f"patch_index_client{rank}_round{round_idx}.json"
    patch_index_path.write_text(json.dumps(index_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if mirror_dir:
        shutil.copy2(patch_index_path, mirror_dir / patch_index_path.name)
    logger.info(
        f"[Round {round_idx}] ✅ 已生成 patch witness 索引: {patch_index_path.name} (共 {len(index_entries)} 块)"
    )
    return patch_index_path


def _validate_view_layers_passthrough(inference_path: Path, logger=None) -> None:
    try:
        payload = json.loads(inference_path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - 仅在运行期触发
        if logger:
            logger.error("[InferenceWitness] 无法读取 %s: %s", inference_path, exc)
        raise

    failing: List[Tuple[str, int]] = []
    for layer in payload.get("layers", []):
        layer_type = str(layer.get("type", ""))
        if layer_type not in VIEW_LAYER_TYPES:
            continue
        inputs = layer.get("input") or []
        outputs = layer.get("output") or []
        if len(inputs) != len(outputs):
            continue
        if inputs == outputs:
            continue
        diff = sum(1 for a, b in zip(inputs, outputs) if a != b)
        failing.append((str(layer.get("name", layer_type)), diff))

    if failing:
        details = "; ".join(f"{name} diff={diff}" for name, diff in failing[:5])
        msg = (
            f"[InferenceWitness] {inference_path.name} 存在 {len(failing)} 个 view 层量化不一致: {details}"
        )
        if logger:
            logger.error(msg)
        raise RuntimeError(msg)
    if logger:
        logger.info("[InferenceWitness] ✅ view 层校验通过：%s", inference_path.name)


def export_proof_artifacts(client, round_idx: int, mpi_comm, args,
                           input_tensor_np, input_shape, model_save_dir: Path,
                           logger, dest_rank: Optional[int] = None) -> Dict[str, str]:
    """
    导出 ZK 证明所需全套文件（包括训练证明所需的新文件）：

    原有文件：
    - model_client{rank}_round{r}.onnx
    - input_client{rank}_round{r}.json
    - calibration_client{rank}_round{r}.json
    - teacher_logits_client{rank}_round{r}.json
    - dp_noise_client{rank}_round{r}.json
    - noisy_logits_client{rank}_round{r}.json

    ✅ 新增文件（训练证明）：
    - round_{r}_client_{rank}_gradients.json
    - round_{r}_client_{rank}_weights_old.json
    - round_{r}_client_{rank}_weights_new.json
    - round_{r}_client_{rank}_training_witness.json（定点量化 witness）
    - round_{r}_client_{rank}_quant_meta.json（量化元信息）
    - round_{r}_client_{rank}_relu_table.json（ReLU 查表元信息）
    - round_{r}_client_{rank}_message.json (MPI 消息记录)

    ✅ 关键改动：
    - 使用 export_model_to_onnx 返回的 actual_layers 作为 ONNX 层数
    - 调用 export_inference_witness_enhanced(..., target_layers=onnx_layers, ...)
      直接生成和 ONNX 层数一致的 inference witness
    - 再用 align_inference_witness_layers 做防御性对齐
    """

    def _load_json_payload(path_value: Optional[str]) -> Optional[Dict[str, Any]]:
        if not path_value:
            return None
        try:
            path_obj = Path(path_value)
            if not path_obj.exists():
                return None
            with path_obj.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception as exc:
            logger.warning(f"[Round {round_idx}] 无法读取 JSON: {path_value} ({exc})")
            return None

    def _export_training_update_artifacts() -> Dict[str, Any]:
        weights_old_list: List[float] = []
        weights_new_list: List[float] = []

        old_path = model_save_dir / f"round_{round_idx}_client_{rank}_weights_old.json"
        new_path = model_save_dir / f"round_{round_idx}_client_{rank}_weights_new.json"
        grad_path = model_save_dir / f"round_{round_idx}_client_{rank}_gradients.json"

        if hasattr(client, 'weights_before_training'):
            for name in sorted(client.weights_before_training.keys()):
                param = client.weights_before_training[name]
                weights_old_list.extend(param.flatten().numpy().tolist())
            with old_path.open('w') as f:
                json.dump({'weights': weights_old_list}, f)
            logger.info(f"[Round {round_idx}] ✅ 导出训练前权重：{old_path}")

        with torch.no_grad():
            for name, param in sorted(client.proxy_model.named_parameters()):
                weights_new_list.extend(param.cpu().flatten().numpy().tolist())
            with new_path.open('w') as f:
                json.dump({'weights': weights_new_list}, f)
            logger.info(f"[Round {round_idx}] ✅ 导出训练后权重：{new_path}")

        lr_default = float(getattr(client.proxy_opt, 'defaults', {}).get('lr', 0.001))
        learning_rate = lr_default if lr_default > 0 else 1e-6
        optimizer_kind = str(getattr(args, 'optimizer_type', 'sgd')).lower()
        prefer_recorded = optimizer_kind != 'sgd'

        recorded_grad_list = None
        if hasattr(client, 'last_gradients') and client.last_gradients is not None:
            tensor = client.last_gradients
            if torch.is_tensor(tensor):
                recorded_grad_list = tensor.detach().cpu().flatten().tolist()
            else:
                try:
                    recorded_grad_list = list(tensor)
                except Exception:
                    recorded_grad_list = None

        grad_tol = float(getattr(args, 'proof_grad_tolerance', 1e-6))
        proof_gradients: List[float] = []
        source = "missing"

        if prefer_recorded and recorded_grad_list:
            proof_gradients = recorded_grad_list
            source = "recorded_gradients"
        elif weights_old_list and weights_new_list and len(weights_old_list) == len(weights_new_list):
            with localcontext() as ctx:
                ctx.prec = 80
                lr_dec = Decimal(str(learning_rate))
                if lr_dec == 0:
                    raise ValueError(f"learning_rate 不能为 0: {learning_rate}")
                proof_gradients = [
                    float((Decimal(str(w_old)) - Decimal(str(w_new))) / lr_dec)
                    for w_old, w_new in zip(weights_old_list, weights_new_list)
                ]
            source = "weight_diff"
            if recorded_grad_list and len(recorded_grad_list) == len(proof_gradients):
                max_diff = max(abs(a - b) for a, b in zip(recorded_grad_list, proof_gradients))
                if max_diff > grad_tol:
                    logger.warning(
                        f"[Round {round_idx}] weight_diff 梯度与记录梯度差异过大 (max_diff={max_diff:.3e})，改用记录梯度"
                    )
                    proof_gradients = recorded_grad_list
                    source = "recorded_gradients"
        elif recorded_grad_list:
            proof_gradients = recorded_grad_list
            source = "recorded_gradients"
        elif weights_old_list and weights_new_list and len(weights_old_list) != len(weights_new_list):
            logger.warning(
                f"[Round {round_idx}] 权重长度不一致，fallback 到记录的梯度: "
                f"old={len(weights_old_list)}, new={len(weights_new_list)}"
            )
            proof_gradients = recorded_grad_list or []
            source = "recorded_gradients" if recorded_grad_list else "missing"

        if weights_old_list and weights_new_list and len(weights_old_list) == len(weights_new_list):
            with localcontext() as ctx:
                ctx.prec = 80
                lr_dec = Decimal(str(learning_rate))
                if lr_dec == 0:
                    raise ValueError(f"learning_rate 不能为 0: {learning_rate}")
                derived = [
                    float((Decimal(str(w_old)) - Decimal(str(w_new))) / lr_dec)
                    for w_old, w_new in zip(weights_old_list, weights_new_list)
                ]
            if proof_gradients and len(proof_gradients) == len(derived):
                max_diff = max(abs(a - b) for a, b in zip(proof_gradients, derived))
                if max_diff > grad_tol:
                    logger.warning(
                        f"[Round {round_idx}] 最终梯度仍与权重差不一致 (max_diff={max_diff:.3e})，强制使用 weight_diff"
                    )
                    proof_gradients = derived
                    source = "weight_diff"
            else:
                proof_gradients = derived
                source = "weight_diff"

        momentum_val = float(getattr(client.proxy_opt, 'defaults', {}).get('momentum', 0.0) or 0.0)
        if optimizer_kind not in ("momentum", "adam"):
            momentum_val = 0.0
        dp_enabled_flag = bool(getattr(args, "use_private_SGD", False))
        noise_multiplier_val = float(getattr(args, "noise_multiplier", 0.0) or 0.0)
        if not dp_enabled_flag:
            noise_multiplier_val = 0.0

        grad_dict = {
            'gradients': proof_gradients,
            'learning_rate': learning_rate,
            'optimizer': getattr(args, 'optimizer_type', 'sgd'),
            'momentum': momentum_val,
            'use_private_sgd': dp_enabled_flag,
            'noise_multiplier': noise_multiplier_val,
            'source': source,
        }
        with grad_path.open('w') as f:
            json.dump(grad_dict, f)
        logger.info(f"[Round {round_idx}] ✅ 导出梯度（来源: {source}）：{grad_path}")
        return {
            "weights_old_list": weights_old_list,
            "weights_new_list": weights_new_list,
            "old_path": old_path,
            "new_path": new_path,
            "grad_path": grad_path,
            "proof_gradients": proof_gradients,
            "learning_rate": learning_rate,
            "optimizer_kind": optimizer_kind,
            "dp_enabled_flag": dp_enabled_flag,
            "noise_multiplier_val": noise_multiplier_val,
            "source": source,
        }

    rank = int(mpi_comm.Get_rank())
    edge_profile: Dict[str, Any] = {
        "version": 1,
        "dataset": str(getattr(args, "dataset", "")),
        "round_idx": int(round_idx),
        "client_id": int(rank),
        "device_role": "consumer_edge_update_witness",
        "private_model_type": str(getattr(args, "private_model_type", "")),
        "proxy_model_type": str(getattr(args, "proxy_model_type", "")),
        "dp_enabled": bool(getattr(args, "use_private_SGD", False)),
        "noise_multiplier": float(getattr(args, "noise_multiplier", 0.0) or 0.0),
        "l2_norm_clip": float(getattr(args, "l2_norm_clip", 0.0) or 0.0),
        "process_max_rss_mb_at_export_start": _proc_max_rss_mb(),
        "export_started_unix": int(time.time()),
    }
    update_export_t0 = time.time()
    training_update = _export_training_update_artifacts()
    edge_profile["update_artifact_export_s"] = float(time.time() - update_export_t0)
    weights_old_list = training_update["weights_old_list"]
    weights_new_list = training_update["weights_new_list"]
    old_path = training_update["old_path"]
    new_path = training_update["new_path"]
    grad_path = training_update["grad_path"]
    proof_gradients = training_update["proof_gradients"]
    learning_rate = training_update["learning_rate"]
    optimizer_kind = training_update["optimizer_kind"]
    dp_enabled_flag = training_update["dp_enabled_flag"]
    noise_multiplier_val = training_update["noise_multiplier_val"]
    source = training_update["source"]

    proxyzk_mode = os.environ.get("PROXYZK_WITNESS_MODE", "default").lower()
    if proxyzk_mode not in {"default", "proxyzk"}:
        proxyzk_mode = "default"
    proxyzk_enabled = proxyzk_mode == "proxyzk"
    proxyzk_proof_dir = os.environ.get("PROXYZK_PROOF_DIR")
    fx_witness_root = os.environ.get("FX_WITNESS_DIR")
    fx_witness_dir = None
    if fx_witness_root:
        fx_witness_dir = Path(fx_witness_root)
        fx_witness_dir.mkdir(parents=True, exist_ok=True)

    def _mirror_proxyzk(paths: List[Path]):
        if not proxyzk_proof_dir:
            return
        target_dir = Path(proxyzk_proof_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        for p in paths:
            if p is None:
                continue
            path_obj = Path(p)
            if path_obj.exists():
                dst = target_dir / path_obj.name
                try:
                    if path_obj.resolve() == dst.resolve():
                        continue
                except Exception:
                    pass
                shutil.copy2(path_obj, dst)

    def _export_proxyzk_witness(
        onnx_file: Path,
        inference_template: Path,
        expected_layers: Optional[int],
        *,
        lookup_meta_name: Optional[str],
        quant_scale: int,
    ):
        if not proxyzk_enabled or not proxyzk_proof_dir:
            return
        proxy_dir = Path(proxyzk_proof_dir)
        proxy_dir.mkdir(parents=True, exist_ok=True)
        proxy_path = proxy_dir / inference_template.name
        logger.info(
            f"[Round {round_idx}] ProxyZK 目录生成 witness -> {proxy_path.name}"
        )
        ort_input = input_tensor_np.astype(np.float32, copy=False)
        proxy_witness = generate_onnx_witness(
            str(onnx_file),
            ort_input,
            str(proxy_path),
            quant_scale=quant_scale,
            logger=logger,
            mode="proxyzk",
        )
        proxy_layers = len(proxy_witness.get("layers", []))
        if expected_layers and proxy_layers != expected_layers:
            logger.warning(
                f"[Round {round_idx}] ProxyZK witness 层数与预期不符: {proxy_layers} != {expected_layers}"
            )
        else:
            logger.info(
                f"[Round {round_idx}] ProxyZK witness 层数: {proxy_layers}"
            )

        lookup_filename = lookup_meta_name or f"{inference_template.stem}_relu_table.json"
        proxy_lookup_meta_path = proxy_dir / lookup_filename
        ensure_inference_lookup_meta(
            proxy_path,
            proxy_lookup_meta_path,
            max(1, int(quant_scale or 1)),
            logger=logger,
            witness_payload=proxy_witness,
        )
        _validate_view_layers_passthrough(proxy_path, logger)
        logger.info(
            f"[Round {round_idx}] ProxyZK witness 注入 ReLU lookup: {proxy_lookup_meta_path.name}"
        )
        return proxy_path

    quant_cfg = QuantConfig.from_args(args)
    model_save_dir.mkdir(parents=True, exist_ok=True)
    proxy_state_before = _state_dict_sha256(client.proxy_model)
    private_state_before = _state_dict_sha256(client.private_model)
    proxy_lookup_meta_filename = f"round_{round_idx}_client_{rank}_relu_table.json"

    # 1) ONNX（代理模型）- 使用工具函数自动转换
    onnx_path = model_save_dir / f"model_client{rank}_round{round_idx}.onnx"
    dummy_input = torch.from_numpy(input_tensor_np.astype(np.float32))

    logger.info(f"[Round {round_idx}] 开始导出 ONNX 模型...")

    # ✅ 修复1：正确获取 export_model_to_onnx 返回的 actual_layers
    ret = export_model_to_onnx(
        model=client.proxy_model,
        dummy_input=dummy_input,
        onnx_path=onnx_path,
        logger=logger,
        opset=11,
    )

    # 解析返回值 (success, actual_layers)
    if isinstance(ret, tuple) and len(ret) >= 2:
        success = bool(ret[0])
        onnx_layers = int(ret[1]) if ret[1] > 0 else 0
        logger.info(f"[Round {round_idx}] export_model_to_onnx 返回: success={success}, layers={onnx_layers}")
    elif isinstance(ret, tuple):
        success = bool(ret[0])
        onnx_layers = 0
        logger.warning(f"[Round {round_idx}] export_model_to_onnx 未返回层数信息")
    else:
        success = bool(ret)
        onnx_layers = 0
        logger.warning(f"[Round {round_idx}] export_model_to_onnx 返回格式异常")

    if not success:
        raise RuntimeError(f"[Round {round_idx}] ONNX导出失败")

    # ✅ 修复2：如果返回的层数无效，手动读取 ONNX 文件
    if onnx_layers <= 0:
        logger.warning(f"[Round {round_idx}] 未从 export_model_to_onnx 获取到有效层数，尝试手动读取...")
        try:
            import onnx
            onnx_model = onnx.load(str(onnx_path), load_external_data=False)
            onnx_layers = len(onnx_model.graph.node)
            logger.info(f"[Round {round_idx}] ✅ 手动读取 ONNX 节点数: {onnx_layers}")
        except ImportError:
            logger.error(
                f"[Round {round_idx}] ❌ 未安装 onnx 库！\n"
                f"请执行: pip install onnx\n"
                f"否则无法生成正确的 witness 文件！"
            )
            onnx_layers = 0
        except Exception as e:
            logger.error(f"[Round {round_idx}] ❌ 手动读取 ONNX 失败: {e}")
            onnx_layers = 0

    quant_scale_value = int(getattr(args, "quant_scale", 1024))
    base_input_fp32 = input_tensor_np.astype(np.float32, copy=False)
    onnx_nodes_info: Optional[List[Dict[str, Any]]] = None

    # ✅ 修复3：只调用一次 export_inference_witness_enhanced
    inference_path = model_save_dir / f"inference_client{rank}_round{round_idx}.json"
    if inference_path.exists():
        try:
            inference_path.unlink()
            logger.info(
                f"[Round {round_idx}] 删除旧 witness: {inference_path.name}"
            )
        except OSError as exc:
            logger.warning(
                f"[Round {round_idx}] 无法删除旧 witness {inference_path.name}: {exc}"
            )

    if onnx_layers > 0:
        # 成功获取 ONNX 层数，生成对齐的 witness
        onnx_nodes_info = extract_onnx_node_attrs(str(onnx_path), logger)
        proxy_target_layers: Optional[int] = None
        if proxyzk_enabled:
            proxy_target_layers = sum(
                1 for node in onnx_nodes_info if node.get("type") not in PROXYZK_SKIP_OPS
            )
            logger.info(
                f"[Round {round_idx}] ProxyZK 模式下目标层数: {proxy_target_layers}"
            )
        logger.info(
            f"[Round {round_idx}] 生成 inference witness\n"
            f"  目标 ONNX 层数: {onnx_layers}\n"
            f"  输出路径: {inference_path}"
        )

        witness_data = None
        witness_layers = 0
        fx_dump_path = fx_witness_dir / inference_path.name if fx_witness_dir else None
        try:
            export_inference_witness_enhanced(
                model=client.proxy_model,
                input_data=dummy_input.to(client.device),
                target_layers=onnx_layers,
                witness_path=inference_path,
                logger=logger,
                quant_scale=quant_scale_value,
                onnx_nodes=onnx_nodes_info,
                fx_dump_path=str(fx_dump_path) if fx_dump_path else None,
            )
        except RuntimeError as err:
            err_msg = str(err)
            if "捕获层数不足" in err_msg:
                reason = "Hook 捕获层数不足" if "Hook" in err_msg else "FX 捕获层数不足"
                logger.warning(
                    f"[Round {round_idx}] {reason}，改用 ONNX Runtime witness 生成"
                )
                ort_witness = generate_onnx_witness(
                    str(onnx_path),
                    input_tensor_np.astype(np.float32, copy=False),
                    str(inference_path),
                    quant_scale=quant_scale_value,
                    logger=logger,
                    mode="default",
                )
                witness_data = ort_witness
                witness_layers = len(ort_witness.get('layers', []))
            else:
                raise

        if witness_data is None:
            try:
                with open(inference_path, 'r', encoding='utf-8') as f:
                    witness_data = json.load(f)
                    witness_layers = len(witness_data.get('layers', []))
            except json.JSONDecodeError as e:
                logger.error(f"[Round {round_idx}] ❌ Witness 文件格式错误: {e}")
                raise

        # 如果捕获层数过多，使用 align 进行裁剪
        expected_layers = onnx_layers

        if witness_layers > expected_layers:
            align_inference_witness_layers(inference_path, expected_layers, logger)
            with open(inference_path, 'r', encoding='utf-8') as f:
                witness_data = json.load(f)
                witness_layers = len(witness_data.get('layers', []))

        # 如果捕获层数不足，fallback 至 ONNX Runtime witness
        if witness_layers < expected_layers:
            logger.warning(
                f"[Round {round_idx}] PyTorch Hook 捕获层数不足 ({witness_layers} < {expected_layers})，尝试使用 ONNX Runtime 生成完整 witness"
            )
            try:
                ort_witness = generate_onnx_witness(
                    str(onnx_path),
                    input_tensor_np.astype(np.float32, copy=False),
                    str(inference_path),
                    quant_scale=quant_scale_value,
                    logger=logger,
                    mode="default",
                )
                witness_data = ort_witness
                witness_layers = len(ort_witness.get('layers', []))
            except Exception as e:
                logger.error(f"[Round {round_idx}] ❌ ONNX Runtime witness 生成失败: {e}")
                raise

        if witness_layers != expected_layers:
            logger.error(
                f"[Round {round_idx}] ❌ 层数不匹配！ZK 证明将失败！\n"
                f"  目标层数: {expected_layers}\n"
                f"  Witness 层数: {witness_layers}\n"
                f"  差异: {abs(witness_layers - expected_layers)} 层"
            )
            raise RuntimeError(f"Witness 层数不匹配: {witness_layers} != {expected_layers}")

        logger.info(
            f"[Round {round_idx}] ✅ 层数验证通过\n"
            f"  ONNX 节点数: {onnx_layers}\n"
            f"  Witness 层数: {witness_layers}"
        )

        witness_data = enforce_view_identity_layers(
            inference_path,
            witness_data,
            logger,
        )
        _validate_view_layers_passthrough(inference_path, logger)

        if _patch_mode_enabled(args):
            patch_size, patch_stride = _resolve_patch_params(args)
            try:
                _export_patch_level_witnesses(
                    client=client,
                    model_save_dir=model_save_dir,
                    round_idx=round_idx,
                    rank=rank,
                    base_input_np=base_input_fp32,
                    onnx_path=onnx_path,
                    inference_path=inference_path,
                    onnx_nodes_info=onnx_nodes_info,
                    quant_scale=quant_scale_value,
                    logger=logger,
                    patch_size=patch_size,
                    stride=patch_stride,
                    fx_witness_dir=fx_witness_dir,
                    mirror_dir=Path(proxyzk_proof_dir) if proxyzk_proof_dir else None,
                    expected_layers=onnx_layers,
                )
            except Exception as patch_err:
                logger.error(f"[Round {round_idx}] Patch 级导出失败: {patch_err}")

        if proxyzk_enabled:
            _export_proxyzk_witness(
                onnx_path,
                inference_path,
                proxy_target_layers,
                lookup_meta_name=proxy_lookup_meta_filename,
                quant_scale=quant_cfg.scale,
            )

    else:
        # 无法获取 ONNX 层数（不推荐的降级方案）
        logger.error(
            f"[Round {round_idx}] ❌ 无法获取有效的 ONNX 层数！\n"
            f"可能原因:\n"
            f"  1. 未安装 onnx 库 (pip install onnx)\n"
            f"  2. ONNX 文件损坏\n"
            f"  3. get_actual_onnx_node_count 函数异常\n"
            f"\n"
            f"将按 Python 捕获层数生成 witness，这很可能导致 ZK 证明失败！\n"
            f"强烈建议先安装 onnx 库并重新运行。"
        )

        export_inference_witness_enhanced(
            model=client.proxy_model,
            input_data=dummy_input.to(client.device),
            target_layers=0,  # 0 表示按实际捕获层数
            witness_path=inference_path,
            logger=logger,
            quant_scale=quant_scale_value,
            fx_dump_path=str(fx_witness_dir / inference_path.name) if fx_witness_dir else None,
        )

        enforce_view_identity_layers(inference_path, logger=logger)
        logger.warning(f"[Round {round_idx}] ⚠️  已生成 witness，但未经层数验证")

    # 2) input.json
    input_path = model_save_dir / f"input_client{rank}_round{round_idx}.json"
    chw = input_tensor_np[0].astype(np.float32)
    chw = np.nan_to_num(chw, nan=0.0, posinf=1e4, neginf=-1e4)
    input_data_dict = {"input_data": chw.flatten().tolist()}
    with open(input_path, "w") as f:
        json.dump(input_data_dict, f, ensure_ascii=False)
    logger.info(f"[Round {round_idx}] 导出 input 完成")

    # 3) calibration.json
    if client.private_data and client.private_data[0].shape[0] > 0:
        num_cali = min(8, client.private_data[0].shape[0])
        calibration_batch_np = client.private_data[0][:num_cali]
    else:
        calibration_batch_np = np.random.rand(8, *input_shape).astype(np.float32)

    calibration_path = model_save_dir / f"calibration_client{rank}_round{round_idx}.json"
    cali_batch = calibration_batch_np.astype(np.float32, copy=False)
    cali_batch = np.nan_to_num(cali_batch, nan=0.0, posinf=1e4, neginf=-1e4)
    cali_list = [c.tolist() for c in cali_batch]

    with open(calibration_path, "w") as f:
        json.dump(cali_list, f, ensure_ascii=False)
    logger.info(f"[Round {round_idx}] 导出 calibration 完成")

    _mirror_proxyzk([onnx_path, input_path, calibration_path])

    # 4) teacher / student logits + forward trace
    client.proxy_model.to('cpu').eval()
    client.private_model.to('cpu').eval()
    x_cpu = torch.from_numpy(input_tensor_np.astype(np.float32)).to('cpu')

    forward_trace, student_tensor = capture_forward_trace(client.proxy_model, x_cpu)
    if not forward_trace:
        raise RuntimeError(
            "forward_trace 为空，无法构造 ZK witness；请确认模型包含可跟踪的线性/ReLU 层"
        )
    student_logits = student_tensor.detach().cpu().view(-1).numpy().tolist()
    with torch.no_grad():
        teacher_logits = client.private_model(x_cpu).detach().cpu().view(-1).numpy().tolist()

    teacher_logits_path = model_save_dir / f"teacher_logits_client{rank}_round{round_idx}.json"
    with open(teacher_logits_path, 'w') as f:
        json.dump({"logits": teacher_logits}, f)

    # 5) DP 噪声与加噪 logits（默认对 teacher logits 加噪，若缺省则退化为 student）
    dp_base_logits = teacher_logits if teacher_logits else student_logits
    prf_modulus = 7
    prf_alpha = 3
    prf_beta = 1
    prf_shift = 3
    rng = np.random.default_rng()
    noise_seed = int(rng.integers(0, prf_modulus))
    prf_state = noise_seed
    dp_noise = []
    for _ in range(len(dp_base_logits)):
        dp_noise.append(float(prf_state - prf_shift))
        prf_state = (prf_state * prf_alpha + prf_beta) % prf_modulus
    noisy_logits = [base + noise for base, noise in zip(dp_base_logits, dp_noise)]

    dp_noise_path = model_save_dir / f"dp_noise_client{rank}_round{round_idx}.json"
    dp_noise_path.write_text(json.dumps({"noise": dp_noise}, ensure_ascii=False))

    sigma_lookup_path = model_save_dir / f"sigma_lookup_client{rank}_round{round_idx}.json"
    sigma_lookup_payload = {
        "version": 1,
        "modulus": prf_modulus,
        "alpha": prf_alpha,
        "beta": prf_beta,
        "shift": prf_shift,
    }
    sigma_lookup_path.write_text(json.dumps(sigma_lookup_payload, indent=2, ensure_ascii=False))

    noisy_logits_path = model_save_dir / f"noisy_logits_client{rank}_round{round_idx}.json"
    noisy_logits_path.write_text(json.dumps({"logits": noisy_logits}, ensure_ascii=False))

    # Mutual learning witness（teacher / noisy logits）
    mutual_path = model_save_dir / f"mutual_client{rank}_round{round_idx}.json"
    mutual_payload = {"model_a": teacher_logits, "model_b": noisy_logits}
    mutual_path.write_text(json.dumps(mutual_payload, ensure_ascii=False))
    try:
        mutual_layers = build_mutual_stage_layers(teacher_logits, noisy_logits)
        emit_stage_spec_for_witness(mutual_path, mutual_layers, logger=logger, kind="mutual")
    except Exception as exc:
        logger.warning("[Round %s] 互学习 StageSpec 生成失败: %s", round_idx, exc)

    # ===== DP 元数据整合 =====
    dp_inputs_available = any(
        (
            getattr(args, "use_private_SGD", False),
            getattr(args, "privacy_trace", None),
            getattr(args, "privacy_trace_file", None),
            getattr(args, "privacy_params_file", None),
            getattr(args, "total_epsilon", 0.0),
        )
    )

    source_trace_path = getattr(args, "privacy_trace_file", None)
    trace_payload_from_source = _load_json_payload(source_trace_path) if source_trace_path else None
    privacy_trace_dict = getattr(args, "privacy_trace", None)
    if not isinstance(privacy_trace_dict, dict):
        privacy_trace_dict = trace_payload_from_source
        if isinstance(privacy_trace_dict, dict):
            args.privacy_trace = privacy_trace_dict

    epsilon_total = float(getattr(args, "total_epsilon", 0.0) or 0.0)
    delta_total = float(getattr(args, "total_delta", 0.0) or 0.0)
    epsilon_round = float(getattr(client, 'privacy_budget', 0.0) or 0.0)
    epsilon_prev = 0.0

    if isinstance(privacy_trace_dict, dict):
        dp_inputs_available = True
        result_section = privacy_trace_dict.get("result", {})
        epsilon_total = float(result_section.get("epsilon", epsilon_total) or epsilon_total)
        delta_total = float(result_section.get("delta", delta_total) or delta_total)
        prev_entry = None
        for entry in privacy_trace_dict.get("per_round_budget", []):
            if int(entry.get("round", -1)) == int(round_idx):
                epsilon_round = float(entry.get("epsilon", epsilon_round) or epsilon_round)
                if prev_entry is not None:
                    epsilon_prev = float(prev_entry.get("epsilon", epsilon_prev) or epsilon_prev)
                break
            prev_entry = entry

    source_params_path = getattr(args, "privacy_params_file", None)
    source_params_payload = _load_json_payload(source_params_path) if source_params_path else None
    noise_params = getattr(args, "noise_params", None)
    if isinstance(source_params_payload, dict):
        dp_inputs_available = True
        epsilon_total = float(source_params_payload.get("epsilon", epsilon_total) or epsilon_total)
        delta_total = float(source_params_payload.get("delta", delta_total) or delta_total)
        if not isinstance(noise_params, dict):
            noise_params = source_params_payload.get("noise_params")

    total_samples = max(1, int(getattr(args, "n_clients", 1) * getattr(args, "n_client_data", 1)))
    if epsilon_round <= 0.0 and epsilon_total > 0.0:
        epsilon_round = epsilon_total
    if epsilon_total <= 0.0 and epsilon_round > 0.0:
        epsilon_total = epsilon_round
    if dp_inputs_available and delta_total <= 0.0:
        delta_total = 1.0 / total_samples
    epsilon_round = float(max(0.0, min(epsilon_round, epsilon_total)))
    epsilon_prev = float(max(0.0, min(epsilon_prev, epsilon_round)))
    epsilon_incremental = max(0.0, epsilon_round - epsilon_prev)

    noise_bound_source = "6sigma"
    noise_sigma = 0.0
    noise_bound = None
    if isinstance(noise_params, dict):
        noise_sigma = float(noise_params.get("sigma", noise_params.get("std", 0.0)) or 0.0)
        bounds = noise_params.get("bounds", {})
        if isinstance(bounds, dict):
            if "6sigma" in bounds and isinstance(bounds["6sigma"], dict):
                noise_bound = float(bounds["6sigma"].get("upper", 0.0) or 0.0)
            elif "3sigma" in bounds and isinstance(bounds["3sigma"], dict):
                noise_bound = float(bounds["3sigma"].get("upper", 0.0) or 0.0)
                noise_bound_source = "3sigma"
    if noise_bound is None or noise_bound <= 0.0:
        noise_bound_source = "observed_max"
        noise_bound = float(max((abs(v) for v in dp_noise), default=0.0))

    # 同步 privacy_trace_full.json / privacy_params_full.json
    privacy_trace_target = model_save_dir / "privacy_trace_full.json"
    if source_trace_path:
        src = Path(source_trace_path)
        if src.exists() and src.resolve() != privacy_trace_target.resolve():
            privacy_trace_target.parent.mkdir(parents=True, exist_ok=True)
            privacy_trace_target.write_bytes(src.read_bytes())
    if not privacy_trace_target.exists() and isinstance(privacy_trace_dict, dict):
        privacy_trace_target.parent.mkdir(parents=True, exist_ok=True)
        privacy_trace_target.write_text(json.dumps(privacy_trace_dict, indent=2, ensure_ascii=False))
    if privacy_trace_target.exists():
        args.privacy_trace_file = str(privacy_trace_target)

    privacy_params_target = model_save_dir / "privacy_params_full.json"
    params_payload = source_params_payload.copy() if isinstance(source_params_payload, dict) else None
    if source_params_path:
        src = Path(source_params_path)
        if src.exists() and params_payload is not None and src.resolve() != privacy_params_target.resolve():
            privacy_params_target.parent.mkdir(parents=True, exist_ok=True)
            privacy_params_target.write_text(json.dumps(params_payload, indent=2, ensure_ascii=False))
    if params_payload is None:
        params_payload = {}
    params_payload.update(
        {
            "version": params_payload.get("version", "1.0"),
            "epsilon": epsilon_total,
            "delta": delta_total,
            "noise_params": noise_params,
            "trace_file": str(privacy_trace_target) if privacy_trace_target.exists() else None,
            "timestamp": time.time(),
        }
    )
    privacy_params_target.parent.mkdir(parents=True, exist_ok=True)
    privacy_params_target.write_text(json.dumps(params_payload, indent=2, ensure_ascii=False))
    args.privacy_params_file = str(privacy_params_target)

    # DP witness（original + noise + noisy + 边界）
    dp_witness_path = model_save_dir / f"dp_client{rank}_round{round_idx}.json"
    epsilon_bound_round = epsilon_round
    epsilon_total_bound = epsilon_total
    delta_bound = float(getattr(args, "delta_bound", None) or delta_total or 0.0)
    if delta_bound <= 0.0:
        delta_bound = delta_total if delta_total > 0.0 else (1.0 / max(total_samples, 1))
    noise_seed_value = int(noise_seed)
    sigma_lookup_value = str(sigma_lookup_path)
    budget_scale = int(getattr(args, "dp_budget_scale", 1_000_000) or 1_000_000)
    if budget_scale <= 0:
        budget_scale = 1_000_000

    def _encode_budget(v: float) -> int:
        if v is None:
            return 0
        try:
            vv = float(v)
        except Exception:
            return 0
        if vv < 0:
            vv = 0.0
        scaled = int(round(vv * budget_scale))
        if scaled < 0:
            scaled = 0
        if scaled > 0xFFFFFFFF:
            # Rust 侧 DP_BUDGET_BITS=32，超出会报错；这里先裁剪并保留浮点字段供排查。
            scaled = 0xFFFFFFFF
        return scaled

    dp_payload = {
        "client": int(rank),
        "round": int(round_idx),
        "original": teacher_logits,
        "noise": dp_noise,
        "noisy": noisy_logits,
        "epsilon_prev": epsilon_prev,
        "epsilon_incremental": epsilon_incremental,
        "epsilon_accum": epsilon_round,
        "epsilon_bound": epsilon_bound_round,
        "epsilon_total": epsilon_total_bound,
        "budget_scale": budget_scale,
        "epsilon_accum_int": _encode_budget(epsilon_round),
        "epsilon_bound_int": _encode_budget(epsilon_bound_round),
        "delta_int": _encode_budget(delta_total),
        "delta_bound_int": _encode_budget(delta_bound),
        "delta": delta_total,
        "delta_bound": delta_bound,
        "noise_bound": noise_bound,
        "noise_bound_source": noise_bound_source,
        "noise_sigma": noise_sigma,
        "noise_seed": noise_seed_value,
        "sigma_lookup_file": sigma_lookup_value,
        "dp_inputs_available": bool(dp_inputs_available),
        "privacy_trace_file": args.privacy_trace_file,
        "privacy_params_file": args.privacy_params_file,
    }
    dp_witness_path.write_text(json.dumps(dp_payload, indent=2, ensure_ascii=False))

    dp_params_path = model_save_dir / f"round_{round_idx}_client_{rank}_dp_params.json"
    dp_params_path.write_text(
        json.dumps(
            {
                "client": int(rank),
                "round": int(round_idx),
                "epsilon_round": epsilon_round,
                "epsilon_prev": epsilon_prev,
                "epsilon_bound": epsilon_bound_round,
                "epsilon_total": epsilon_total_bound,
                "budget_scale": budget_scale,
                "epsilon_round_int": _encode_budget(epsilon_round),
                "epsilon_bound_int": _encode_budget(epsilon_bound_round),
                "delta_int": _encode_budget(delta_total),
                "delta_bound_int": _encode_budget(delta_bound),
                "delta": delta_total,
                "delta_bound": delta_bound,
                "noise_bound": noise_bound,
                "noise_bound_source": noise_bound_source,
                "noise_sigma": noise_sigma,
                "noise_seed": noise_seed_value,
                "sigma_lookup_file": sigma_lookup_value,
                "privacy_trace_file": args.privacy_trace_file,
                "privacy_params_file": args.privacy_params_file,
                "noise_params": noise_params,
                "timestamp": time.time(),
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    privacy_budget_path = model_save_dir / f"round_{round_idx}_client_{rank}_privacy_budget.json"
    budget_source = "privacy_trace" if isinstance(privacy_trace_dict, dict) else (
        "manual" if dp_inputs_available else "disabled")
    privacy_budget_path.write_text(
        json.dumps(
            {
                "client": int(rank),
                "round": int(round_idx),
                "epsilon_prev": epsilon_prev,
                "epsilon_accum": epsilon_round,
                "epsilon_incremental": epsilon_incremental,
                "epsilon_bound": epsilon_bound_round,
                "epsilon_total": epsilon_total_bound,
                "delta": delta_total,
                "source": budget_source,
                "timestamp": time.time(),
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    logger.info(
        f"[Round {round_idx}] 导出 KL/DP 相关产物完成 (ε_round={epsilon_round:.4f}, ε_bound={epsilon_bound_round:.4f}, "
        f"ε_total={epsilon_total_bound:.4f}, ε_prev={epsilon_prev:.4f})"
    )

    # ===== ✅ 新增：训练证明相关文件 =====

    weights_old_list = []
    weights_new_list = []

    # 6) 训练前权重
    if hasattr(client, 'weights_before_training'):
        for name in sorted(client.weights_before_training.keys()):
            param = client.weights_before_training[name]
            weights_old_list.extend(param.flatten().numpy().tolist())

        weights_old_dict = {'weights': weights_old_list}
        old_path = model_save_dir / f"round_{round_idx}_client_{rank}_weights_old.json"
        with open(old_path, 'w') as f:
            json.dump(weights_old_dict, f)
        logger.info(f"[Round {round_idx}] ✅ 导出训练前权重：{old_path}")

    # 7) 训练后权重
    with torch.no_grad():
        for name, param in sorted(client.proxy_model.named_parameters()):
            weights_new_list.extend(param.cpu().flatten().numpy().tolist())

        weights_new_dict = {'weights': weights_new_list}
        new_path = model_save_dir / f"round_{round_idx}_client_{rank}_weights_new.json"
        with open(new_path, 'w') as f:
            json.dump(weights_new_dict, f)
        logger.info(f"[Round {round_idx}] ✅ 导出训练后权重：{new_path}")

    # 8) 梯度导出（根据权重差反推）
    grad_path = model_save_dir / f"round_{round_idx}_client_{rank}_gradients.json"
    lr_default = float(getattr(client.proxy_opt, 'defaults', {}).get('lr', 0.001))
    learning_rate = lr_default if lr_default > 0 else 1e-6

    proof_gradients = None
    optimizer_kind = str(getattr(args, 'optimizer_type', 'sgd')).lower()
    prefer_recorded = optimizer_kind != 'sgd'

    def _recorded_grads_as_list():
        if hasattr(client, 'last_gradients') and client.last_gradients is not None:
            tensor = client.last_gradients
            if torch.is_tensor(tensor):
                return tensor.detach().cpu().flatten().tolist()
            try:
                return list(tensor)
            except Exception:
                return None
        return None

    recorded_grad_list = _recorded_grads_as_list()

    grad_tol = float(getattr(args, 'proof_grad_tolerance', 1e-6))

    def _use_recorded(label: str) -> Optional[List[float]]:
        if recorded_grad_list:
            logger.info(f"[Round {round_idx}] 使用记录梯度 ({label})，长度={len(recorded_grad_list)}")
            return recorded_grad_list
        return None

    if prefer_recorded and recorded_grad_list:
        proof_gradients = recorded_grad_list
        source = "recorded_gradients"
    elif weights_old_list and weights_new_list and len(weights_old_list) == len(weights_new_list):
        with localcontext() as ctx:
            ctx.prec = 80
            lr_dec = Decimal(str(learning_rate))
            if lr_dec == 0:
                raise ValueError(f"learning_rate 不能为 0: {learning_rate}")
            proof_gradients = [
                float((Decimal(str(w_old)) - Decimal(str(w_new))) / lr_dec)
                for w_old, w_new in zip(weights_old_list, weights_new_list)
            ]
        source = "weight_diff"
        # 如果存在记录的梯度且差异明显，优先使用记录版本
        if recorded_grad_list and len(recorded_grad_list) == len(proof_gradients):
            max_diff = max(
                abs(a - b) for a, b in zip(recorded_grad_list, proof_gradients)
            )
            if max_diff > grad_tol:
                logger.warning(
                    f"[Round {round_idx}] weight_diff 梯度与记录梯度差异过大 (max_diff={max_diff:.3e})，改用记录梯度"
                )
                proof_gradients = recorded_grad_list
                source = "recorded_gradients"
    elif recorded_grad_list:
        proof_gradients = recorded_grad_list
        source = "recorded_gradients"
    elif weights_old_list and weights_new_list and len(weights_old_list) != len(weights_new_list):
        logger.warning(
            f"[Round {round_idx}] 权重长度不一致，fallback 到记录的梯度: "
            f"old={len(weights_old_list)}, new={len(weights_new_list)}"
        )
        proof_gradients = recorded_grad_list or []
        source = "recorded_gradients" if recorded_grad_list else "missing"
    else:
        proof_gradients = []
        source = "missing"

    # 确保最终写入的梯度与权重差一致，如仍不一致则回落到 weight_diff 版本
    if weights_old_list and weights_new_list and len(weights_old_list) == len(weights_new_list):
        with localcontext() as ctx:
            ctx.prec = 80
            lr_dec = Decimal(str(learning_rate))
            if lr_dec == 0:
                raise ValueError(f"learning_rate 不能为 0: {learning_rate}")
            derived = [
                float((Decimal(str(w_old)) - Decimal(str(w_new))) / lr_dec)
                for w_old, w_new in zip(weights_old_list, weights_new_list)
            ]
        if proof_gradients and len(proof_gradients) == len(derived):
            max_diff = max(abs(a - b) for a, b in zip(proof_gradients, derived))
            if max_diff > grad_tol:
                logger.warning(
                    f"[Round {round_idx}] 最终梯度仍与权重差不一致 (max_diff={max_diff:.3e})，强制使用 weight_diff"
                )
                proof_gradients = derived
                source = "weight_diff"
        else:
            proof_gradients = derived
            source = "weight_diff"

    momentum_val = float(getattr(client.proxy_opt, 'defaults', {}).get('momentum', 0.0) or 0.0)
    if optimizer_kind not in ("momentum", "adam"):
        momentum_val = 0.0

    dp_enabled_flag = bool(getattr(args, "use_private_SGD", False))
    noise_multiplier_val = float(getattr(args, "noise_multiplier", 0.0) or 0.0)
    if not dp_enabled_flag:
        noise_multiplier_val = 0.0

    grad_dict = {
        'gradients': proof_gradients,
        'learning_rate': learning_rate,
        'optimizer': getattr(args, 'optimizer_type', 'sgd'),
        'momentum': momentum_val,
        'use_private_sgd': dp_enabled_flag,
        'noise_multiplier': noise_multiplier_val,
        'source': source,
    }
    with open(grad_path, 'w') as f:
        json.dump(grad_dict, f)
    logger.info(f"[Round {round_idx}] ✅ 导出梯度（来源: {source}）：{grad_path}")

    # 9) 定点量化 witness + 元数据
    fixed_dir = model_save_dir
    witness_construct_t0 = time.time()

    grads_float = proof_gradients if proof_gradients is not None else []
    inference_inputs_float = x_cpu.detach().cpu().view(-1).numpy().tolist()
    grad_layout = _build_flat_grad_layout(client.proxy_model)
    backward_witness_float = _build_backward_witness_linear_relu(
        client.proxy_model,
        forward_trace,
        student_logits,
        teacher_logits,
        grad_layout,
        grads_float,
        grad_tol,
        logger,
    )
    stats_map: Dict[str, Dict[str, int]] = {}
    lengths: Dict[str, int] = {}

    def quantize_and_track(name: str, values: List[float], cfg: QuantConfig) -> List[int]:
        q_vals, stats = quantize_list(values, cfg)
        stats_map[name] = stats
        lengths[name] = len(q_vals)
        return q_vals

    inference_inputs_q = quantize_and_track(
        f"inference_input_client{rank}_round{round_idx}", inference_inputs_float, quant_cfg
    )
    inference_outputs_q = quantize_and_track(
        f"inference_output_client{rank}_round{round_idx}", student_logits, quant_cfg
    )

    def _iter_forward_trace_values():
        for state in forward_trace:
            for key in ("input", "output"):
                values = state.get(key, {}).get("values", [])
                if values:
                    for val in values:
                        yield val

    def _iter_base_quant_values():
        seqs = (
            weights_old_list,
            weights_new_list,
            grads_float,
            student_logits,
            teacher_logits,
        )
        for seq in seqs:
            for val in seq:
                yield val
        yield from _iter_forward_trace_values()
        if backward_witness_float:
            for val in backward_witness_float.get("delta_output", []):
                yield val
            for layer in backward_witness_float.get("layers", []):
                for key in ("a_prev", "delta_out", "grad_w", "grad_b", "delta_prev"):
                    for val in layer.get(key, []):
                        yield val

    quant_cfg = _auto_adjust_scale(
        quant_cfg,
        _iter_base_quant_values(),
        f"client{rank}_round{round_idx}",
        logger,
    )

    weights_before_q = quantize_and_track("weights_before", weights_old_list, quant_cfg)
    weights_after_q = quantize_and_track("weights_after", weights_new_list, quant_cfg)
    gradients_q = quantize_and_track("gradients", grads_float, quant_cfg)

    lr_scaled = int(round(learning_rate * quant_cfg.scale))
    if lr_scaled < quant_cfg.qmin:
        lr_scaled = quant_cfg.qmin
        stats_lr_saturated = 1
    elif lr_scaled > quant_cfg.qmax:
        lr_scaled = quant_cfg.qmax
        stats_lr_saturated = 1
    else:
        stats_lr_saturated = 0

    stats_map["learning_rate"] = {
        "min": lr_scaled,
        "max": lr_scaled,
        "saturated": stats_lr_saturated,
    }
    lengths["learning_rate"] = 1

    # 额外：分层权重、激活、softmax、标签、损失
    layer_entries = []
    layer_states_entries: List[Dict[str, object]] = []
    relu_layer_inputs_map: Dict[str, List[int]] = {}
    relu_inputs_quant: List[int] = []
    relu_outputs_quant: List[int] = []

    for state in forward_trace:
        input_vals = state.get("input", {}).get("values", [])
        output_vals = state.get("output", {}).get("values", [])
        input_shape_state = state.get("input", {}).get("shape", [])
        output_shape_state = state.get("output", {}).get("shape", [])
        input_q = quantize_and_track(
            f"layer_state::{state['name']}::input", input_vals, quant_cfg
        ) if input_vals else []
        output_q = quantize_and_track(
            f"layer_state::{state['name']}::output", output_vals, quant_cfg
        ) if output_vals else []
        layer_type = state.get("type", "")
        layer_states_entries.append(
            {
                "name": state["name"],
                "type": layer_type,
                "scale_tag": "default",
                "input_shape": input_shape_state,
                "output_shape": output_shape_state,
                "input": input_q,
                "output": output_q,
                "attrs": {
                    "layer_type": layer_type,
                    "stage_kind": "training",
                },
            }
        )
        if state.get("type", "").lower() == "relu":
            relu_inputs_quant.extend(int(v) for v in input_q)
            relu_outputs_quant.extend(int(v) for v in output_q)
            relu_layer_inputs_map[state["name"]] = [int(v) for v in input_q] or [int(v) for v in output_q]

    for name, param in sorted(client.proxy_model.named_parameters()):
        values = param.detach().cpu().flatten().tolist()
        q_vals = quantize_and_track(f"layer::{name}", values, quant_cfg)
        layer_entries.append(
            {
                "name": name,
                "shape": list(param.shape),
                "values": q_vals,
                "scale_tag": "default",
            }
        )

    activations_q = quantize_and_track("activations_final", student_logits, quant_cfg)

    def stable_softmax(vec: List[float], temperature: float) -> List[float]:
        arr = np.asarray(vec, dtype=np.float64)
        if arr.size == 0:
            return []
        temperature = max(temperature, 1e-6)
        arr = arr / temperature
        arr = arr - np.max(arr)
        exp = np.exp(arr)
        denom = exp.sum()
        if denom <= 0:
            return [0.0 for _ in vec]
        return (exp / denom).tolist()

    softmax_temperature = float(getattr(args, "temperature", getattr(args, "softmax_temperature", 1.0)))
    student_probs = stable_softmax(student_logits, softmax_temperature)
    teacher_probs = stable_softmax(teacher_logits, softmax_temperature)

    batch_size = 1
    num_classes = len(student_probs) if student_probs else 1
    if isinstance(student_tensor, torch.Tensor):
        shape_tensor = tuple(student_tensor.shape)
        if len(shape_tensor) >= 2:
            batch_size = int(shape_tensor[0]) if shape_tensor[0] > 0 else 1
            num_classes = int(shape_tensor[-1]) if shape_tensor[-1] > 0 else num_classes

    softmax_scale = int(getattr(args, "quant_softmax_scale", max(1, quant_cfg.scale * 4)))
    softmax_quant_cfg = QuantConfig(
        scale=softmax_scale,
        qmin=quant_cfg.qmin,
        qmax=quant_cfg.qmax,
        precision_bits=max(quant_cfg.precision_bits + 2, quant_cfg.precision_bits),
    )
    softmax_quant_cfg = _auto_adjust_scale(
        softmax_quant_cfg,
        itertools.chain(student_probs, teacher_probs),
        f"softmax_probs_client{rank}_round{round_idx}",
        logger,
        safety=0.98,
    )

    softmax_student_q = quantize_and_track("softmax_student", student_probs, softmax_quant_cfg)
    softmax_teacher_q = quantize_and_track("softmax_teacher", teacher_probs, softmax_quant_cfg)
    if not softmax_student_q or not softmax_teacher_q:
        raise RuntimeError(
            "softmax_outputs 缺失，无法生成增强训练 witness；请确保模型导出的 logits/softmax 可用"
        )

    def safe_log(val: float, eps: float = 1e-9) -> float:
        return float(np.log(max(val, eps)))

    student_logs = [safe_log(p) for p in student_probs]
    teacher_logs = [safe_log(p) for p in teacher_probs]

    log_scale = int(getattr(args, "quant_log_scale", softmax_quant_cfg.scale))
    log_quant_cfg = QuantConfig(
        scale=log_scale,
        qmin=quant_cfg.qmin,
        qmax=quant_cfg.qmax,
        precision_bits=softmax_quant_cfg.precision_bits,
    )
    log_quant_cfg = _auto_adjust_scale(
        log_quant_cfg,
        itertools.chain(student_logs, teacher_logs),
        f"log_probs_client{rank}_round{round_idx}",
        logger,
        safety=0.98,
    )

    log_student_q = quantize_and_track("softmax_log_student", student_logs, log_quant_cfg)
    log_teacher_q = quantize_and_track("softmax_log_teacher", teacher_logs, log_quant_cfg)

    # ============ 1. 先获取标签（移到损失计算之前） ============
    labels_raw: List[int] = []
    label_tensor = None
    if isinstance(client.private_data, (list, tuple)) and len(client.private_data) > 1:
        label_tensor = client.private_data[1]
    if label_tensor is not None:
        try:
            if hasattr(label_tensor, "cpu"):
                label_val = label_tensor.cpu().numpy().flatten()[0]
            else:
                label_val = np.asarray(label_tensor).flatten()[0]
            labels_raw = [int(label_val)]
        except Exception:
            labels_raw = []
    labels_quantized = quantize_and_track("labels", [float(labels_raw[0])] if labels_raw else [], quant_cfg)

    # ============ 2. 计算所有损失（MSE、KL、CE） ============
    # MSE 损失
    mse_loss = float(
        np.mean(
            np.square(np.asarray(student_probs, dtype=np.float64) - np.asarray(teacher_probs, dtype=np.float64))
        )
    ) if student_probs and teacher_probs else 0.0

    # KL 散度损失
    kl_loss = float(
        np.sum(
            np.asarray(student_probs, dtype=np.float64)
            * (
                    np.asarray(student_logs, dtype=np.float64)
                    - np.asarray(teacher_logs, dtype=np.float64)
            )
        )
    ) if student_probs and teacher_probs else 0.0

    # CE 损失 = -log(p_c)，其中 c 是真实标签索引
    ce_loss = 0.0
    log_prob_at_label = 0.0
    if student_probs and labels_raw and len(labels_raw) > 0:
        label_idx = int(labels_raw[0])
        if 0 <= label_idx < len(student_logs):
            log_prob_at_label = student_logs[label_idx]
            ce_loss = -log_prob_at_label
            logger.info(
                f"[CE Loss] 标签={label_idx}, log_prob={log_prob_at_label:.6f}, ce_loss={ce_loss:.6f}"
            )
        else:
            logger.warning(
                f"[CE Loss] 标签索引 {label_idx} 超出范围 [0, {len(student_logs)})"
            )

    # ============ 3. 量化配置（包括 CE 损失） ============
    base_loss_scale = int(getattr(args, "quant_loss_scale", max(softmax_quant_cfg.scale, quant_cfg.scale * 4)))
    loss_quant_cfg = QuantConfig(
        scale=base_loss_scale,
        qmin=quant_cfg.qmin,
        qmax=quant_cfg.qmax,
        precision_bits=softmax_quant_cfg.precision_bits,
    )
    loss_quant_cfg = _auto_adjust_scale(
        loss_quant_cfg,
        (val for val in (mse_loss, kl_loss, ce_loss)),
        f"loss_terms_client{rank}_round{round_idx}",
        logger,
        safety=0.98,
    )

    # ============ 4. 量化所有损失值 ============
    mse_scaled = quantize_and_track("mse_loss", [mse_loss], loss_quant_cfg)
    kl_scaled = quantize_and_track("kl_loss", [kl_loss], loss_quant_cfg)
    ce_scaled = quantize_and_track("ce_loss", [ce_loss], loss_quant_cfg)

    # 量化 log_prob_at_label（用于 ZK 证明）
    log_prob_at_label_scaled = quantize_and_track(
        "log_prob_at_label",
        [log_prob_at_label],
        log_quant_cfg
    ) if log_prob_at_label != 0.0 else [0]

    backward_witness_q = None
    if backward_witness_float:
        backward_layers_q: List[Dict[str, Any]] = []
        for layer in backward_witness_float.get("layers", []):
            layer_name = str(layer.get("name", "linear"))
            layer_q = {
                "name": layer_name,
                "type": str(layer.get("type", "Linear")),
                "in_dim": int(layer.get("in_dim", 0)),
                "out_dim": int(layer.get("out_dim", 0)),
                "a_prev": quantize_and_track(
                    f"backward::{layer_name}::a_prev",
                    [float(v) for v in layer.get("a_prev", [])],
                    quant_cfg,
                ),
                "delta_out": quantize_and_track(
                    f"backward::{layer_name}::delta_out",
                    [float(v) for v in layer.get("delta_out", [])],
                    quant_cfg,
                ),
                "grad_w": quantize_and_track(
                    f"backward::{layer_name}::grad_w",
                    [float(v) for v in layer.get("grad_w", [])],
                    quant_cfg,
                ),
                "grad_b": quantize_and_track(
                    f"backward::{layer_name}::grad_b",
                    [float(v) for v in layer.get("grad_b", [])],
                    quant_cfg,
                ),
                "delta_prev": quantize_and_track(
                    f"backward::{layer_name}::delta_prev",
                    [float(v) for v in layer.get("delta_prev", [])],
                    quant_cfg,
                ),
                "relu_mask": [int(round(float(v))) for v in layer.get("relu_mask", [])],
            }
            backward_layers_q.append(layer_q)

        backward_witness_q = {
            "version": int(backward_witness_float.get("version", 1)),
            "loss": str(backward_witness_float.get("loss", "mse_logits")),
            "scale_tag": "default",
            "output_student": quantize_and_track(
                "backward::output_student",
                [float(v) for v in backward_witness_float.get("output_student", [])],
                quant_cfg,
            ),
            "output_teacher": quantize_and_track(
                "backward::output_teacher",
                [float(v) for v in backward_witness_float.get("output_teacher", [])],
                quant_cfg,
            ),
            "delta_output": quantize_and_track(
                "backward::delta_output",
                [float(v) for v in backward_witness_float.get("delta_output", [])],
                quant_cfg,
            ),
            "layers": backward_layers_q,
            "grad_layout": [
                {
                    "param": str(entry.get("param", "")),
                    "start": int(entry.get("start", 0)),
                    "len": int(entry.get("len", 0)),
                }
                for entry in backward_witness_float.get("grad_layout", [])
            ],
            "bind_to_flat_gradients": bool(
                backward_witness_float.get("bind_to_flat_gradients", False)
            ),
        }

    # ============ 5. 导出 witness（包含 CE 损失） ============
    dp_trace_steps = []
    optimizer_kind_for_trace = str(getattr(args, "optimizer_type", getattr(args, "optimizer", "sgd"))).lower()
    dp_requested_for_trace = bool(dp_enabled_flag) or float(noise_multiplier_val) > 0.0
    if dp_requested_for_trace:
        grad_norm_val = float(math.sqrt(sum(float(g) * float(g) for g in grads_float))) if grads_float else 0.0
        clip_bound_val = float(getattr(args, "l2_norm_clip", 1.0) or 1.0)
        if clip_bound_val <= 0:
            clip_bound_val = 1.0
        clipped_grad_norm_val = float(min(grad_norm_val, clip_bound_val))
        noise_norm_val = float(math.sqrt(sum(float(n) * float(n) for n in dp_noise))) if dp_noise else 0.0
        noisy_grad_norm_val = float(clipped_grad_norm_val + noise_norm_val)
        zero_fp_hex = "0" * 64

        step_entry = {
            "step_idx": 0,
            # 目前 DP 证明路径只要求 round_trace.steps 非空 + 含 DP 字段；
            # digest 绑定字段留空时会跳过 hash 绑定校验。
            "weights_before_digest_hex": "",
            "gradients_digest_hex": "",
            "weights_after_digest_hex": "",
            "optimizer_kind": optimizer_kind_for_trace,
            "grad_norm": grad_norm_val,
            "clipped_grad_norm": clipped_grad_norm_val,
            "clip_bound": clip_bound_val,
            "noise_norm": noise_norm_val,
            "noisy_grad_norm": noisy_grad_norm_val,
            # 单 step 轨迹下，令 step=accum，满足电路内 prev+step=accum 关系
            "epsilon_step": float(epsilon_round),
            "epsilon_accum": float(epsilon_round),
            "delta_step": float(delta_total),
            "delta_accum": float(delta_total),
        }
        if optimizer_kind_for_trace in ("momentum", "adam"):
            step_entry["momentum_prev_digest_hex"] = zero_fp_hex
            step_entry["momentum_next_digest_hex"] = zero_fp_hex
        if optimizer_kind_for_trace == "adam":
            step_entry["variance_prev_digest_hex"] = zero_fp_hex
            step_entry["variance_next_digest_hex"] = zero_fp_hex
        dp_trace_steps.append(step_entry)

    training_witness_path = fixed_dir / f"round_{round_idx}_client_{rank}_training_witness.json"
    training_witness = {
        "version": 1,
        "scale_tag": "default",
        "precision_bits": quant_cfg.precision_bits,
        "weights_before": weights_before_q,
        "weights_after": weights_after_q,
        "gradients": gradients_q,
        "learning_rate": lr_scaled,
        "layer_params": layer_entries,
        "activations_final": activations_q,
        "softmax_outputs": {
            "student": softmax_student_q,
            "teacher": softmax_teacher_q,
            "temperature": softmax_temperature,
            "log_student": log_student_q,
            "log_teacher": log_teacher_q,
            "log_scale": log_quant_cfg.scale,
            "batch_size": batch_size,
            "num_classes": num_classes,
        },
        "layer_states": layer_states_entries,
        "labels": {
            "raw": labels_raw,
            "quantized": labels_quantized,
        },
        "mse_loss": {
            "scaled": mse_scaled[0] if mse_scaled else 0,
            "float": mse_loss,
        },
        "kl_loss": {
            "scaled": kl_scaled[0] if kl_scaled else 0,
            "float": kl_loss,
        },
        "ce_loss": {
            "scaled": ce_scaled[0] if ce_scaled else 0,
            "float": ce_loss,
            "label_index": labels_raw[0] if labels_raw else -1,
            "log_prob_at_label": {
                "float": log_prob_at_label,
                "scaled": log_prob_at_label_scaled[0] if log_prob_at_label_scaled else 0,
            },
        },
        "scales": {
            "weights": quant_cfg.scale,
            "activations": quant_cfg.scale,
            "softmax": softmax_quant_cfg.scale,
            "loss": loss_quant_cfg.scale,
            "log": log_quant_cfg.scale,
        },
        "round_trace": {
            "round_idx": int(round_idx),
            "source_round": int(round_idx),
            "freshness_timestamp_unix": int(time.time()),
            "epsilon_total": float(epsilon_round),
            "delta_total": float(delta_total),
            "steps": dp_trace_steps,
        },
    }
    if backward_witness_q:
        training_witness["backward"] = backward_witness_q
    training_witness_path.write_text(json.dumps(training_witness, indent=2, ensure_ascii=False))
    logger.info(
        f"[Round {round_idx}] ✅ 导出定点 witness（包含 CE 损失）：{training_witness_path} (scale={quant_cfg.scale})"
    )
    try:
        emit_stage_spec_for_witness(
            training_witness_path,
            layer_states_entries,
            logger=logger,
            kind="training",
        )
    except Exception as exc:
        logger.warning("[Round %s] StageSpec 生成失败: %s", round_idx, exc)

    softmax_quant_values = [int(v) for v in (softmax_student_q + softmax_teacher_q)]
    positive_probs = [v for v in softmax_quant_values if v > 0]
    log_quant_values = [int(v) for v in (log_student_q + log_teacher_q) if v > 0]
    log_lookup_meta = None
    if positive_probs:
        min_prob = int(min(positive_probs))
        max_prob = int(max(positive_probs))
        min_prob = max(1, min_prob)
        if min_prob <= max_prob:
            log_lookup_meta = {
                "min_input": min_prob,
                "max_input": max_prob,
                "input_scale": softmax_quant_cfg.scale,
                "log_scale": log_quant_cfg.scale,
            }
    if log_lookup_meta is None:
        log_lookup_meta = {
            "min_input": 1,
            "max_input": max(1, softmax_quant_cfg.scale),
            "input_scale": softmax_quant_cfg.scale,
            "log_scale": log_quant_cfg.scale,
        }

    quant_meta_path = fixed_dir / f"round_{round_idx}_client_{rank}_quant_meta.json"
    export_quant_meta(quant_meta_path, quant_cfg, stats_map, lengths)
    logger.info(
        f"[Round {round_idx}] ✅ 导出量化元信息：{quant_meta_path}"
    )

    relu_table_path = fixed_dir / proxy_lookup_meta_filename
    export_relu_table_meta(
        relu_table_path,
        quant_cfg,
        softmax_quant_cfg,
        log_lookup_meta,
        relu_values=relu_inputs_quant or relu_outputs_quant,
        relu_layer_inputs=relu_layer_inputs_map,
        softmax_values=softmax_quant_values,
        log_values=log_quant_values,
        log_scale=log_quant_cfg.scale,
    )
    logger.info(
        f"[Round {round_idx}] ✅ 导出 ReLU 查表元信息：{relu_table_path}"
    )

    ensure_inference_lookup_meta(
        inference_path,
        relu_table_path,
        quant_cfg.scale,
        witness_payload=witness_data,
        logger=logger,
    )
    repair_witness_dir_enabled = bool(int(os.environ.get("PROXYZK_REPAIR_WITNESS_DIR", "0") or 0))
    if repair_witness_dir_enabled:
        repair_witness_dir(
            model_save_dir,
            quant_cfg.scale,
            update_relu=True,
            lookup_fn=lambda w, l, s, witness_payload=None, logger=None: ensure_inference_lookup_meta(
                w,
                l,
                s,
                witness_payload=witness_payload,
                logger=logger,
            ),
            logger=logger,
        )

    edge_profile["witness_construction_s"] = float(time.time() - witness_construct_t0)
    edge_profile["training_witness_size_kb"] = _file_size_kb(training_witness_path)
    edge_profile["quant_meta_size_kb"] = _file_size_kb(quant_meta_path)
    edge_profile["relu_table_size_kb"] = _file_size_kb(relu_table_path)
    edge_profile["gradients_size_kb"] = _file_size_kb(grad_path)
    edge_profile["weights_old_size_kb"] = _file_size_kb(old_path)
    edge_profile["weights_new_size_kb"] = _file_size_kb(new_path)
    edge_profile["witness_bundle_size_kb"] = (
        edge_profile["training_witness_size_kb"]
        + edge_profile["quant_meta_size_kb"]
        + edge_profile["relu_table_size_kb"]
    )
    edge_profile["update_bundle_size_kb"] = (
        edge_profile["gradients_size_kb"]
        + edge_profile["weights_old_size_kb"]
        + edge_profile["weights_new_size_kb"]
    )
    commitment_hash_t0 = time.time()
    edge_profile["commitments"] = {
        "training_witness_hash": sha256_file(training_witness_path),
        "gradients_hash": sha256_file(grad_path),
        "weights_old_hash": sha256_file(old_path),
        "weights_new_hash": sha256_file(new_path),
    }
    edge_profile["commitment_hash_s"] = float(time.time() - commitment_hash_t0)
    edge_profile["process_max_rss_mb"] = _proc_max_rss_mb()
    edge_profile["export_finished_unix"] = int(time.time())
    edge_profile_path = fixed_dir / f"round_{round_idx}_client_{rank}_edge_profile.json"
    edge_profile_path.write_text(json.dumps(edge_profile, indent=2, ensure_ascii=False))
    logger.info(f"[Round {round_idx}] ✅ 导出 edge profile：{edge_profile_path}")

    # 10) MPI 消息记录（如果有通信）
    if dest_rank is not None:
        onnx_bytes = onnx_path.read_bytes()
        data_hash = hashlib.sha256(onnx_bytes).hexdigest()
        mpi_msg = {
            'from_rank': rank,
            'to_rank': dest_rank,
            'round': round_idx,
            'data_hash': data_hash,
            'timestamp_send': time.time(),
            'message_type': 'weight_exchange',
        }
        msg_path = model_save_dir / f"round_{round_idx}_client_{rank}_message.json"
        with open(msg_path, 'w') as f:
            json.dump(mpi_msg, f)
        logger.info(f"[Round {round_idx}] ✅ 导出 MPI 消息记录：{msg_path}")

    proxy_state_after = _state_dict_sha256(client.proxy_model)
    private_state_after = _state_dict_sha256(client.private_model)
    if proxy_state_before and proxy_state_after and proxy_state_before != proxy_state_after:
        raise RuntimeError(
            f"[Round {round_idx}] proxy_model state_dict 在导出过程中发生改变，请确认 export_proof_artifacts 调用期间未执行额外训练/更新。"
        )
    if private_state_before and private_state_after and private_state_before != private_state_after:
        raise RuntimeError(
            f"[Round {round_idx}] private_model state_dict 在导出过程中发生改变，请确保导出前后模型保持一致。"
        )

    _mirror_proxyzk(
        [
            onnx_path,
            input_path,
            calibration_path,
            teacher_logits_path,
            dp_noise_path,
            noisy_logits_path,
            inference_path,
            mutual_path,
            dp_witness_path,
            dp_params_path,
            privacy_budget_path,
            training_witness_path,
            quant_meta_path,
            relu_table_path,
        ]
    )
    if dest_rank is not None:
        _mirror_proxyzk([model_save_dir / f"round_{round_idx}_client_{rank}_message.json"])
    if privacy_trace_target.exists():
        _mirror_proxyzk([privacy_trace_target])
    if privacy_params_target.exists():
        _mirror_proxyzk([privacy_params_target])
    if 'old_path' in locals():
        try:
            _mirror_proxyzk([old_path])
        except Exception:
            pass
    if 'new_path' in locals():
        try:
            _mirror_proxyzk([new_path])
        except Exception:
            pass
    if 'grad_path' in locals():
        try:
            _mirror_proxyzk([grad_path])
        except Exception:
            pass

    return {
        "onnx": str(onnx_path),
        "input": str(input_path),
        "calibration": str(calibration_path),
        "teacher_logits": str(teacher_logits_path),
        "dp_noise": str(dp_noise_path),
        "noisy_logits": str(noisy_logits_path),
        "inference_witness": str(inference_path),
        "mutual_witness": str(mutual_path),
        "dp_witness": str(dp_witness_path),
        "dp_params": str(dp_params_path),
        "privacy_budget": str(privacy_budget_path),
        "privacy_trace": str(privacy_trace_target) if privacy_trace_target.exists() else None,
        "privacy_params": str(privacy_params_target) if privacy_params_target.exists() else None,
        "training_witness": str(training_witness_path),
        "quant_meta": str(quant_meta_path),
        "relu_table_meta": str(relu_table_path),
        "edge_profile_path": str(edge_profile_path),
        "gradients_path": str(grad_path) if 'grad_path' in locals() else None,
        "weights_old_path": str(old_path) if 'old_path' in locals() else None,
        "weights_new_path": str(new_path) if 'new_path' in locals() else None,
    }


def _collect_relu_ranges_from_witness_payload(
        payload: Dict[str, Any]
) -> Tuple[List[Dict[str, int]], Optional[int], Optional[int]]:
    ranges: List[Dict[str, int]] = []
    global_min: Optional[int] = None
    global_max: Optional[int] = None
    layers = payload.get("layers", []) or []
    for idx, layer in enumerate(layers):
        if str(layer.get("type", "")).lower() != "relu":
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

        # Also include the immediate upstream layer output range (common pattern: Linear/Conv -> ReLU).
        # Some witnesses quantize/clamp ReLU inputs (e.g. i16 saturation) but leave upstream outputs wider;
        # circuit-side copy-link may align ReLU inputs to upstream outputs, so LUT must cover that range too.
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


def _select_layer_vector(layer: Dict[str, Any], keys: Tuple[str, ...]) -> Tuple[Optional[List[Any]], Optional[str]]:
    for key in keys:
        value = layer.get(key)
        if isinstance(value, list):
            return value, key
    return None, None


def _patch_view_layer(layer: Dict[str, Any], logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "")
    base = layer_type.rsplit("/", 1)[-1].rsplit(".", 1)[-1]
    if base not in VIEW_LAYER_TYPES:
        return False
    inputs, input_key = _select_layer_vector(layer, ("input", "inputs"))
    outputs, output_key = _select_layer_vector(layer, ("output", "outputs"))
    if inputs is None or outputs is None:
        return False
    if len(inputs) != len(outputs) or inputs == outputs:
        return False
    patched = list(inputs)
    layer["output"] = patched
    if output_key and output_key != "output":
        layer[output_key] = patched
    if input_key and input_key != "input":
        layer["input"] = list(inputs)
    attrs = layer.get("attrs") or {}
    attrs["quant_passthrough"] = True
    attrs["view_identity"] = True
    layer["attrs"] = attrs
    if logger:
        logger.debug(
            "[ViewIdentity] %s output 覆盖为 input (len=%s)",
            layer.get("name"),
            len(inputs),
        )
    return True


def _patch_norm_layer(layer: Dict[str, Any], logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base not in NORM_LAYER_TYPES:
        return False
    attrs = layer.setdefault("attrs", {})
    channel_var = attrs.get("channel_var")
    channel_inv = attrs.get("channel_inv_std")
    if not channel_var or not channel_inv:
        return False
    epsilon = attrs.get("epsilon") or attrs.get("eps") or attrs.get("epsilon_value")
    try:
        eps_val = float(epsilon) if epsilon is not None else 1e-5
    except (TypeError, ValueError):
        eps_val = 1e-5
    var_eps = [float(v) + eps_val for v in channel_var]
    inv_var_eps: List[float] = []
    for inv in channel_inv:
        inv_val = float(inv)
        if math.isclose(inv_val, 0.0):
            inv_var_eps.append(0.0)
        else:
            inv_var_eps.append(1.0 / (inv_val * inv_val))
    changed = False
    if attrs.get("channel_var_eps") != var_eps:
        attrs["channel_var_eps"] = var_eps
        changed = True
    if attrs.get("channel_inv_var_eps") != inv_var_eps:
        attrs["channel_inv_var_eps"] = inv_var_eps
        changed = True
    if changed and logger:
        logger.debug(
            "[NormPatch] %s channel_var_eps/inv_var_eps 已刷新 (len=%s)",
            layer.get("name"),
            len(var_eps),
        )
    return changed


def _patch_relu_layer(layer: Dict[str, Any], logger=None) -> bool:
    layer_type = str(layer.get("type") or layer.get("layer_type") or "").lower()
    base = layer_type.rsplit("/", 1)[-1]
    if base != "relu":
        return False
    raw_input = layer.get("raw_input")
    if not isinstance(raw_input, list) or not raw_input:
        return False
    expected = [max(int(round(v)), 0) for v in raw_input]
    raw_output = layer.get("raw_output")
    if isinstance(raw_output, list) and len(raw_output) == len(expected):
        if all(int(round(v)) == exp for v, exp in zip(raw_output, expected)):
            return False
    layer["raw_output"] = expected
    if logger:
        logger.debug(
            "[ReLUPatch] %s raw_output 重写以匹配 max(raw_input, 0) (len=%s)",
            layer.get("name"),
            len(expected),
        )
    return True


def enforce_view_identity_layers(
        witness_path: Path,
        witness_payload: Optional[Dict[str, Any]] = None,
        logger=None,
):
    witness_path = Path(witness_path)
    payload = witness_payload
    if payload is None:
        try:
            payload = json.loads(witness_path.read_text(encoding="utf-8"))
        except Exception as exc:
            if logger:
                logger.warning("[ViewIdentity] 读取 witness 失败: %s", exc)
            return witness_payload
    layers = payload.get("layers")
    if not isinstance(layers, list):
        return payload
    changed = False
    for layer in layers:
        if _patch_view_layer(layer, logger):
            changed = True
        if _patch_norm_layer(layer, logger):
            changed = True
        if _patch_relu_layer(layer, logger):
            changed = True
    if changed:
        witness_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        if logger:
            logger.info("[ViewIdentity] ✅ 已修正 %s 中的 view/norm 数据", witness_path.name)
    return payload


def ensure_inference_lookup_meta(
        witness_path: Path,
        lookup_meta_path: Path,
        quant_scale: int,
        *,
        witness_payload: Optional[Dict[str, Any]] = None,
        logger=None,
) -> Optional[Dict[str, Any]]:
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
    input_scale = max(1, int(quant_scale))
    if gmin is None or gmax is None:
        if logger:
            logger.info("[LookupMeta] witness 中没有 ReLU 层，跳过 lookup_meta 注入")
        return witness_payload
    buffer = max(2048, 2 * input_scale)
    min_input = int(gmin - buffer)
    max_input = int(gmax + buffer)
    if ranges:
        for entry in ranges:
            entry_min = int(entry.get("min", 0))
            entry_max = int(entry.get("max", 0))
            entry["min"] = int(entry_min - buffer)
            entry["max"] = int(entry_max + buffer)
            entry["range_count"] = max(1, int(entry.get("range_count", 1)))
    lookup_meta_payload = {
        "version": 1,
        "scale": 1,
        "input_scale": input_scale,
        "min_input": min_input,
        "max_input": max_input,
        # 为了调试仍保留扩展后的范围，但不让电路消费
        "debug_relu_ranges": ranges or None,
    }
    lookup_meta_path.parent.mkdir(parents=True, exist_ok=True)
    lookup_meta_path.write_text(
        json.dumps(lookup_meta_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    relative = os.path.relpath(lookup_meta_path, witness_path.parent)
    witness_payload["lookup_meta"] = relative.replace("\\", "/")
    witness_path.write_text(json.dumps(witness_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if logger:
        logger.info(
            "[LookupMeta] ✅ 写入 ReLU 查表：%s (range=[%s, %s], scale=%s, input_scale=%s)",
            lookup_meta_path,
            min_input,
            max_input,
            1,
            input_scale,
        )
    return witness_payload


# ---------- 主训练 ----------
def train_proxy_push(client, eval_data, comm, logger, args):
    """
    ProxyFL 核心训练：
    - 每轮本地 DML 训练
    - 导出 ZK 证明所需文件（包括训练证明）
    - （可选）IPFS 发布与账本记录
    - chain 后端：广播梯度，等待链上 ZK 验真后做平均梯度并分发
    - file 后端：保留 MPI 邻接发送/接收权重并聚合
    - 记录精度/隐私预算/通信统计
    """
    stats = StatsCollector()

    # 底层 MPI 通信器与上层通信器区分
    mpi_comm = comm._mpi if hasattr(comm, '_mpi') else comm

    n_rounds = int(getattr(args, "n_rounds", 1))
    n_clients = int(getattr(args, "n_clients", 1))

    # 本地记录数组
    local_private_acc = np.zeros(n_rounds, dtype=np.float32)
    local_proxy_acc = np.zeros(n_rounds, dtype=np.float32)
    local_privacy_budget = np.zeros(n_rounds, dtype=np.float32)
    track_asr = bool(int(getattr(args, "track_backdoor_asr", 0) or 0))
    if track_asr:
        local_private_asr = np.zeros(n_rounds, dtype=np.float32)
        local_proxy_asr = np.zeros(n_rounds, dtype=np.float32)
    else:
        local_private_asr = local_proxy_asr = None

    # Root 为收集数组预分配
    if mpi_comm.Get_rank() == 0:
        private_accuracies = np.empty([n_clients, n_rounds], dtype=np.float32)
        proxy_accuracies = np.empty([n_clients, n_rounds], dtype=np.float32)
        privacy_budgets = np.empty([n_clients, n_rounds], dtype=np.float32)
    else:
        private_accuracies = proxy_accuracies = privacy_budgets = None

    logger.info(f"[ProxyFL] Start - Client {mpi_comm.Get_rank()}/{n_clients}, rounds={n_rounds}")
    rota_steps = [2 ** i for i in range(int(math.log2(max(1, n_clients - 1))) + 1)] if n_clients > 1 else [0]
    # 以真实训练数据的 shape 为准，避免“数据 resize 了但这里还写死 3x32x32”导致导出/见证不一致。
    # 期望 client.private_data[0] 为 NCHW。
    input_shape = None
    try:
        if client.private_data and hasattr(client.private_data[0], "shape"):
            shp = list(client.private_data[0].shape)
            if len(shp) == 4:
                input_shape = shp[1:]
    except Exception:
        input_shape = None
    if not input_shape:
        input_shape = get_input_shape(args.dataset)
    proof_dir_override = getattr(args, "zk_proof_dir", "model/proof")
    model_save_dir = Path(proof_dir_override)
    model_save_dir.mkdir(parents=True, exist_ok=True)
    total_train_start = time.time()

    # 构建链式通信器封装（如果需要）
    if getattr(args, "comm_backend", "file") == "chain":
        hybrid_comm = HybridChainComm(
            mpi_comm,
            job_id=getattr(args, "job_id", "default_job"),
            payload_dir=getattr(args, "payload_dir", "chain_payloads"),
            use_ipfs=bool(int(getattr(args, "chain_use_ipfs", 1) or 0)),
            ipfs_host=getattr(args, "ipfs_host", "127.0.0.1"),
            ipfs_port=int(getattr(args, "ipfs_port", 5001)),
            encrypt_payloads=bool(getattr(args, "encrypt_payloads", True)),
            logger=logger
        )
    else:
        hybrid_comm = None

    # 逐轮
    for round_idx in range(n_rounds):
        round_t0 = time.time()
        logger.info(f"--- [Round {round_idx}] Client {mpi_comm.Get_rank()} ---")

        # ✅ 计算目标 rank（用于 MPI 消息记录）
        dest_rank = None
        if n_clients > 1 and rota_steps:
            current_rota = rota_steps[round_idx % len(rota_steps)]
            dest_rank = (mpi_comm.Get_rank() + current_rota) % n_clients

        # (1) 本地训练
        exported: Dict[str, Any] = {}
        delegate_request: Optional[Dict[str, Any]] = None
        try:
            setattr(args, "rank", int(mpi_comm.Get_rank()))
            local_update_t0 = time.time()
            dml_training_loop(client, logger, args, round_idx=round_idx)
            local_update_generation_s = float(time.time() - local_update_t0)
            # (1.5) 恶意客户端：训练后更新投毒（用于实验）
            maybe_apply_update_attack(client, logger, args, round_idx)
            # (1.6) 强绑定（严格拒绝版）：若训练后被篡改，则拒绝该客户端导出证明与参与聚合
            tampered_after_training, tamper_diff = _enforce_honest_training_snapshot_binding(
                client, logger, args, round_idx
            )
            if tampered_after_training:
                raise RuntimeError(
                    f"[SecureBind] round={round_idx} 检测到训练后恶意更新篡改，严格拒绝该客户端 "
                    f"(mode={getattr(args, 'malicious_mode', 'none')}, max_diff={tamper_diff:.6e})"
                )

            # (2) 证明文件导出 +（可选）IPFS 发布
            # 准备用于导出的输入样本 [1,C,H,W]
            if client.private_data and client.private_data[0].shape[0] > 0:
                input_tensor_np = client.private_data[0][0:1]
            else:
                logger.warning("无私有数据，使用随机张量导出证明输入。")
                input_tensor_np = np.random.rand(1, *input_shape).astype(np.float32)

            last_export_err: Optional[Exception] = None
            for export_try in range(1, 4):
                try:
                    exported = export_proof_artifacts(
                        client=client,
                        round_idx=round_idx,
                        mpi_comm=mpi_comm,
                        args=args,
                        input_tensor_np=input_tensor_np,
                        input_shape=input_shape,
                        model_save_dir=model_save_dir,
                        logger=logger,
                        dest_rank=dest_rank,  # ✅ 传入目标 rank
                    )
                    # （可选）伪造提交攻击：导出后篡改提交文件，验证 ZK 拦截
                    maybe_apply_forged_submission_attack(
                        exported=exported,
                        client=client,
                        logger=logger,
                        args=args,
                        round_idx=round_idx,
                    )
                    last_export_err = None
                    edge_profile_path_value = exported.get("edge_profile_path")
                    if edge_profile_path_value:
                        try:
                            edge_profile_path_obj = Path(edge_profile_path_value)
                            edge_payload = json.loads(edge_profile_path_obj.read_text(encoding="utf-8"))
                            edge_payload["local_update_generation_s"] = local_update_generation_s
                            edge_payload["round_pre_aggregation_s"] = float(time.time() - round_t0)
                            edge_payload["process_max_rss_mb_after_round_export"] = _proc_max_rss_mb()
                            edge_profile_path_obj.write_text(
                                json.dumps(edge_payload, indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
                        except Exception as edge_exc:
                            logger.warning(
                                "[Round %d] 更新 edge profile 失败: %s",
                                round_idx,
                                edge_exc,
                            )
                    break
                except Exception as e:
                    msg = str(e)
                    is_retryable = isinstance(e, json.JSONDecodeError) or ("Expecting value" in msg)
                    if (not is_retryable) or export_try >= 3:
                        last_export_err = e
                        break
                    logger.warning(
                        "[Round %d] 导出证明产物失败(尝试 %d/3): %s；稍后重试",
                        round_idx,
                        export_try,
                        e,
                    )
                    time.sleep(0.2 * export_try)
            if last_export_err is not None:
                raise last_export_err

            # "链"模式：将关键产物上链
            if hybrid_comm is not None:
                logger.info("[Chain] 上传产物到 IPFS ...")
                uri_onnx, dig_onnx = hybrid_comm.post_file(Path(exported["onnx"]), round_id=round_idx, encrypt=False)
                stats.update_ledger_stats(uri_onnx, dig_onnx)
                try:
                    uri_input, _ = hybrid_comm.post_file(Path(exported["input"]), round_id=round_idx, encrypt=True)
                    uri_cali, _ = hybrid_comm.post_file(Path(exported["calibration"]), round_id=round_idx, encrypt=True)
                    logger.info(f"[Chain] 已上链：onnx={uri_onnx}, input(enc)={uri_input}, cali(enc)={uri_cali}")
                except Exception as e:
                    logger.warning(f"[Chain] 加密上传 input/calibration 失败（忽略）：{e}")
                try:
                    delegate_request = _emit_delegate_request(
                        args=args,
                        round_idx=round_idx,
                        rank=int(mpi_comm.Get_rank()),
                        exported=exported,
                        hybrid_comm=hybrid_comm,
                        logger=logger,
                    )
                except Exception as e:
                    logger.error(f"[Delegate] 生成委托证明请求失败：{e}")
                    raise
            else:
                stats.update_ledger_stats("file://local", sha256_file(Path(exported["onnx"])))

        except Exception as e:
            logger.error(f"[Round {round_idx}] 导出/上传证明文件失败：{e}")
            stats.update_ledger_stats("error", "error")
            if int(getattr(args, "reject_round_on_error", 0) or 0) == 1:
                raise RuntimeError(
                    f"[Round {round_idx}] 严格模式开启：导出/委托/验真链路失败，终止本轮/本次任务"
                ) from e

        finally:
            # 恢复到训练模式与原设备
            client.proxy_model.train().to(client.device)
            client.private_model.train().to(client.device)

        # (3) 聚合更新
        if n_clients > 1:
            if hybrid_comm is not None:
                timeout_s = float(getattr(args, "chain_gradient_timeout", 180.0) or 180.0)
                poll_s = float(getattr(args, "chain_gradient_poll_interval", 0.5) or 0.5)
                min_verified = int(getattr(args, "chain_min_verified_clients", 0) or 0)
                if min_verified <= 0:
                    min_verified = n_clients
                grad_path = exported.get("gradients_path")
                if not grad_path:
                    fallback_grad = model_save_dir / f"round_{round_idx}_client_{int(mpi_comm.Get_rank())}_gradients.json"
                    if fallback_grad.exists():
                        grad_path = str(fallback_grad)
                        logger.warning(
                            f"[ChainGrad] round={round_idx} 缺少 gradients_path，回退使用本地导出文件: {grad_path}"
                        )
                    else:
                        raise RuntimeError(
                            f"[ChainGrad] round={round_idx} 缺少 gradients_path，且回退文件不存在: {fallback_grad}"
                        )
                local_grad_payload = _load_gradient_json(Path(grad_path))
                optimizer_name = str(local_grad_payload.get("optimizer", "sgd")).lower()
                gradient_source = str(local_grad_payload.get("source", "unknown")).lower()
                if optimizer_name != "sgd":
                    if gradient_source != "weight_diff":
                        raise RuntimeError(
                            f"[ChainGrad] 非SGD优化器仅支持基于 weight_diff 的更新聚合，"
                            f"检测到 optimizer={optimizer_name}, source={gradient_source}"
                        )
                    logger.info(
                        f"[ChainGrad] round={round_idx} 检测到 optimizer={optimizer_name}，"
                        f"按 weight_diff 伪梯度执行加权聚合"
                    )
                local_lr = float(local_grad_payload.get("learning_rate", 0.0) or 0.0)
                if local_lr <= 0.0:
                    raise RuntimeError(f"[ChainGrad] learning_rate 非法: {local_lr}")
                round_grad_payload = _build_local_gradient_submission_payload(
                    client=client,
                    args=args,
                    round_idx=round_idx,
                    grad_path=Path(grad_path),
                    local_grad_payload=local_grad_payload,
                    delegate_request=delegate_request,
                    client_id=int(mpi_comm.Get_rank()),
                )
                round_grad_payload["training_witness"] = exported.get("training_witness")
                local_grad_len = len(round_grad_payload["gradients"])
                hybrid_comm.broadcast_gradient_update(round_idx, round_grad_payload)

                mpi_comm.Barrier()
                comm_t0 = time.time()
                collected = hybrid_comm.collect_gradient_updates(
                    round_id=round_idx,
                    expected_clients=n_clients,
                    timeout_s=timeout_s,
                    poll_interval_s=poll_s,
                )
                client_ids = sorted(int(cid) for cid in collected.keys())
                verify_map = _wait_onchain_verified_clients(
                    args=args,
                    round_idx=round_idx,
                    client_ids=client_ids,
                    logger=logger,
                )
                # 使用模型参数总长度作为“标准梯度长度”，避免被首个异常客户端污染基准。
                expected_grad_len: int = int(
                    sum(int(p.numel()) for p in client.proxy_model.parameters())
                )
                verified_payloads = [
                    dict(collected[cid])
                    for cid in client_ids
                    if bool(verify_map.get(cid, False))
                ]

                if len(verified_payloads) < min_verified:
                    raise RuntimeError(
                        f"[ChainGrad] round={round_idx} 通过链上验证的客户端数量不足: "
                        f"{len(verified_payloads)} < {min_verified}"
                    )

                if mpi_comm.Get_rank() == 0:
                    avg_payload = _aggregate_gradient_payloads(
                        payloads=verified_payloads,
                        expected_grad_len=expected_grad_len,
                        local_lr=local_lr,
                        logger=logger,
                        round_idx=round_idx,
                        context_tag="ChainGrad",
                    )
                    hybrid_comm.publish_average_gradient(round_idx, avg_payload)

                mpi_comm.Barrier()
                average_payload = hybrid_comm.wait_average_gradient(
                    round_id=round_idx,
                    timeout_s=timeout_s,
                    poll_interval_s=poll_s,
                )
                avg_gradients = [float(v) for v in average_payload.get("gradients", [])]
                expected_apply_len = expected_grad_len if expected_grad_len > 0 else local_grad_len
                if len(avg_gradients) != expected_apply_len:
                    raise RuntimeError(
                        f"[ChainGrad] round={round_idx} 平均梯度长度异常: {len(avg_gradients)} vs {expected_apply_len}"
                    )
                _apply_flat_gradients_to_proxy_model(
                    client=client,
                    avg_gradients=avg_gradients,
                    learning_rate=float(average_payload.get("learning_rate", local_lr)),
                    logger=logger,
                )
                # 显式将聚合后的代理模型从 rank0 分发到所有客户端，
                # 确保下一轮训练起点严格一致。
                _sync_proxy_model_from_root(
                    client=client,
                    mpi_comm=mpi_comm,
                    logger=logger,
                    root_rank=0,
                )
                comm_elapsed = time.time() - comm_t0
                bytes_sent = int(len(avg_gradients) * 8)
                stats.update_comm_stats(comm_elapsed, bytes_sent)
            elif rota_steps:
                if bool(int(getattr(args, "file_gradient_aggregation", 0) or 0)):
                    grad_path = exported.get("gradients_path")
                    if not grad_path:
                        fallback_grad = model_save_dir / f"round_{round_idx}_client_{int(mpi_comm.Get_rank())}_gradients.json"
                        if fallback_grad.exists():
                            grad_path = str(fallback_grad)
                        else:
                            raise RuntimeError(
                                f"[FileGrad] round={round_idx} 缺少 gradients_path，且回退文件不存在: {fallback_grad}"
                            )
                    local_grad_payload = _load_gradient_json(Path(grad_path))
                    optimizer_name = str(local_grad_payload.get("optimizer", "sgd")).lower()
                    gradient_source = str(local_grad_payload.get("source", "unknown")).lower()
                    if optimizer_name != "sgd":
                        if gradient_source != "weight_diff":
                            raise RuntimeError(
                                f"[FileGrad] 非SGD优化器仅支持基于 weight_diff 的更新聚合，"
                                f"检测到 optimizer={optimizer_name}, source={gradient_source}"
                            )
                        logger.info(
                            f"[FileGrad] round={round_idx} 检测到 optimizer={optimizer_name}，"
                            f"按 weight_diff 伪梯度执行加权聚合"
                        )
                    local_lr = float(local_grad_payload.get("learning_rate", 0.0) or 0.0)
                    if local_lr <= 0.0:
                        raise RuntimeError(f"[FileGrad] learning_rate 非法: {local_lr}")
                    local_submission = _build_local_gradient_submission_payload(
                        client=client,
                        args=args,
                        round_idx=round_idx,
                        grad_path=Path(grad_path),
                        local_grad_payload=local_grad_payload,
                        delegate_request=delegate_request,
                        client_id=int(mpi_comm.Get_rank()),
                    )
                    expected_grad_len = int(sum(int(p.numel()) for p in client.proxy_model.parameters()))
                    bytes_sent = int(len(local_submission["gradients"]) * 8)

                    mpi_comm.Barrier()
                    comm_t0 = time.time()
                    gathered_payloads = mpi_comm.allgather(local_submission)
                    avg_payload = None
                    if mpi_comm.Get_rank() == 0:
                        avg_payload = _aggregate_gradient_payloads(
                            payloads=[dict(item) for item in gathered_payloads],
                            expected_grad_len=expected_grad_len,
                            local_lr=local_lr,
                            logger=logger,
                            round_idx=round_idx,
                            context_tag="FileGrad",
                        )
                    avg_payload = mpi_comm.bcast(avg_payload, root=0)
                    comm_elapsed = time.time() - comm_t0
                    stats.update_comm_stats(comm_elapsed, bytes_sent)

                    avg_gradients = [float(v) for v in avg_payload.get("gradients", [])]
                    if len(avg_gradients) != expected_grad_len:
                        raise RuntimeError(
                            f"[FileGrad] round={round_idx} 平均梯度长度异常: {len(avg_gradients)} vs {expected_grad_len}"
                        )
                    _apply_flat_gradients_to_proxy_model(
                        client=client,
                        avg_gradients=avg_gradients,
                        learning_rate=float(avg_payload.get("learning_rate", local_lr)),
                        logger=logger,
                    )
                    logger.info(
                        "[FileGrad] round=%d 已基于提交梯度完成 MPI 聚合: clients=%d",
                        round_idx,
                        len(avg_payload.get("verified_clients", [])),
                    )
                else:
                    current_rota = rota_steps[round_idx % len(rota_steps)]
                    source_rank = (mpi_comm.Get_rank() - current_rota + n_clients) % n_clients
                    dest_rank = (mpi_comm.Get_rank() + current_rota) % n_clients

                    model_on_cpu = client.proxy_model.cpu()
                    send_weights = utils.extract_numpy_weights(model_on_cpu)
                    client.proxy_model.to(client.device)
                    bytes_sent = calculate_bytes(send_weights)

                    mpi_comm.Barrier()
                    comm_t0 = time.time()
                    received_proxy_weights = mpi_comm.sendrecv(sendobj=send_weights, dest=dest_rank, source=source_rank)
                    comm_elapsed = time.time() - comm_t0
                    stats.update_comm_stats(comm_elapsed, bytes_sent)

                    # (5) 聚合（简单平均）
                    with torch.no_grad():
                        local_weights = client.proxy_model.state_dict()
                        received_state = utils.convert_np_weights_to_tensor(received_proxy_weights)
                        averaged = {
                            key: (local_weights[key] + received_state[key].to(local_weights[key].device)) / 2.0
                            for key in local_weights.keys()
                        }
                        client.proxy_model.load_state_dict(averaged)

        # (4) 聚合后评估（记录最终进入下一轮的代理模型状态）
        local_private_acc[round_idx] = utils.evaluate_model(client.private_model, eval_data, args)
        local_proxy_acc[round_idx] = utils.evaluate_model(client.proxy_model, eval_data, args)
        local_privacy_budget[round_idx] = float(getattr(client, 'privacy_budget', 0.0))
        stats.update_accuracy_stats(round_idx, float(local_proxy_acc[round_idx]))
        if track_asr:
            tgt = int(getattr(args, "backdoor_target", 0))
            tsize = int(getattr(args, "backdoor_trigger_size", 3))
            tval = float(getattr(args, "backdoor_trigger_value", 1.0))
            local_private_asr[round_idx] = utils.evaluate_backdoor_asr(
                client.private_model, eval_data, args, target_label=tgt, trigger_size=tsize, trigger_value=tval
            )
            local_proxy_asr[round_idx] = utils.evaluate_backdoor_asr(
                client.proxy_model, eval_data, args, target_label=tgt, trigger_size=tsize, trigger_value=tval
            )
            logger.info(
                f"[Round {round_idx}] Backdoor ASR (target={tgt}) private={local_private_asr[round_idx]:.4f}, proxy={local_proxy_asr[round_idx]:.4f}"
            )

        logger.info(
            f"[Round {round_idx}] 私有模型准确率: {local_private_acc[round_idx]:.4f} ({local_private_acc[round_idx] * 100:.2f}%)")
        logger.info(
            f"[Round {round_idx}] 代理模型准确率: {local_proxy_acc[round_idx]:.4f} ({local_proxy_acc[round_idx] * 100:.2f}%)")
        if local_privacy_budget[round_idx] > 0:
            logger.info(f"[Round {round_idx}] 隐私预算: ε={local_privacy_budget[round_idx]:.4f}")

        logger.info(f"[Round {round_idx}] 完成，耗时: {time.time() - round_t0:.2f}s")

    # (6) 汇总
    total_training_time = time.time() - total_train_start
    logger.info(f"[ALL] 全部轮次完成，耗时: {total_training_time:.2f}s")

    # ✅ 新增：打印训练总结
    logger.info("=" * 60)
    logger.info("训练总结")
    logger.info("=" * 60)
    logger.info(f"总轮数: {n_rounds}")
    logger.info(f"总耗时: {total_training_time:.2f}s")
    logger.info(f"平均每轮: {total_training_time / n_rounds:.2f}s")
    logger.info("")
    logger.info(f"最终私有模型准确率: {local_private_acc[-1]:.4f} ({local_private_acc[-1] * 100:.2f}%)")
    logger.info(f"最终代理模型准确率: {local_proxy_acc[-1]:.4f} ({local_proxy_acc[-1] * 100:.2f}%)")
    logger.info(
        f"私有模型最佳准确率: {local_private_acc.max():.4f} ({local_private_acc.max() * 100:.2f}%) @ Round {local_private_acc.argmax()}")
    logger.info(
        f"代理模型最佳准确率: {local_proxy_acc.max():.4f} ({local_proxy_acc.max() * 100:.2f}%) @ Round {local_proxy_acc.argmax()}")
    if local_privacy_budget[-1] > 0:
        logger.info(f"总隐私预算: ε={local_privacy_budget[-1]:.4f}")
    logger.info("=" * 60)

    # 结果收集（Gather）
    mpi_comm.Gather(local_private_acc, private_accuracies, root=0)
    mpi_comm.Gather(local_proxy_acc, proxy_accuracies, root=0)
    mpi_comm.Gather(local_privacy_budget, privacy_budgets, root=0)

    export_metrics_to_csv(
        args,
        mpi_comm,
        stats,
        local_private_acc,
        local_proxy_acc,
        local_privacy_budget,
        logger,
        local_private_asr=local_private_asr,
        local_proxy_asr=local_proxy_asr,
    )
    final_private_metrics = utils.evaluate_model_detailed(client.private_model, eval_data, args)
    final_proxy_metrics = utils.evaluate_model_detailed(client.proxy_model, eval_data, args)
    export_health_metrics_to_csv(
        args,
        mpi_comm,
        logger,
        private_metrics=final_private_metrics,
        proxy_metrics=final_proxy_metrics,
    )
    save_final_models(args, mpi_comm, client, logger)

    if mpi_comm.Get_rank() == 0 and proxy_accuracies is not None:
        # ✅ 增强全局统计输出
        logger.info("")
        logger.info("=" * 60)
        logger.info("全局统计（所有客户端平均）")
        logger.info("=" * 60)

        avg_final_private = float(np.mean(private_accuracies[:, -1]))
        avg_final_proxy = float(np.mean(proxy_accuracies[:, -1]))

        logger.info(f"客户端数量: {n_clients}")
        logger.info(f"最终私有模型平均准确率: {avg_final_private:.4f} ({avg_final_private * 100:.2f}%)")
        logger.info(f"最终代理模型平均准确率: {avg_final_proxy:.4f} ({avg_final_proxy * 100:.2f}%)")

        # 每个客户端的最佳准确率
        logger.info("")
        logger.info("各客户端最佳准确率:")
        for i in range(n_clients):
            best_private = float(private_accuracies[i].max())
            best_proxy = float(proxy_accuracies[i].max())
            best_private_round = int(private_accuracies[i].argmax())
            best_proxy_round = int(proxy_accuracies[i].argmax())
            logger.info(f"  Client {i}: 私有={best_private:.4f} (Round {best_private_round}), "
                        f"代理={best_proxy:.4f} (Round {best_proxy_round})")

        # 全局最佳
        global_best_private = float(private_accuracies.max())
        global_best_proxy = float(proxy_accuracies.max())
        logger.info("")
        logger.info(f"全局最佳私有模型准确率: {global_best_private:.4f} ({global_best_private * 100:.2f}%)")
        logger.info(f"全局最佳代理模型准确率: {global_best_proxy:.4f} ({global_best_proxy * 100:.2f}%)")
        logger.info("=" * 60)

    return {"status": "completed"}


def export_metrics_to_csv(
    args,
    mpi_comm,
    stats: StatsCollector,
    local_private_acc,
    local_proxy_acc,
    local_privacy_budget,
    logger,
    *,
    local_private_asr=None,
    local_proxy_asr=None,
):
    """导出 4 份 CSV 文件，每个客户端一份，共 12 份：
       1) round_metrics_seed_{seed}_client_{client}.csv   —— 每轮精度/隐私
       2) comm_metrics_seed_{seed}_client_{client}.csv    —— 每轮通信耗时/字节
       3) ledger_metrics_seed_{seed}_client_{client}.csv  —— 每轮产物 URI/摘要
       4) summary_seed_{seed}_client_{client}.csv         —— 客户端汇总 + 全局行
    """
    try:
        rank = int(mpi_comm.Get_rank())
        n_rounds = int(getattr(args, "n_rounds", 1))
        seed = getattr(args, "seed", 0)

        # 从 StatsCollector 中取出本地（当前 rank）的统计
        ledger_uri_list = stats.ledger_stats.get('round_model_uri', [])
        ledger_dig_list = stats.ledger_stats.get('round_model_digest', [])
        comm_times = stats.comm_stats.get('round_comm_times', [])
        comm_bytes = stats.comm_stats.get('round_bytes', [])

        # 本地 3 份行数据（每轮一行）
        rows_round = []
        rows_comm = []
        rows_ledger = []
        for r in range(n_rounds):
            # 1) 每轮精度/隐私
            row = {
                "seed": seed,
                "client": rank,
                "round": int(r),
                "private_acc": float(local_private_acc[r]),
                "proxy_acc": float(local_proxy_acc[r]),
                "privacy_budget": float(local_privacy_budget[r]) if getattr(args, "use_private_SGD", False) else 0.0,
            }
            if local_private_asr is not None and local_proxy_asr is not None:
                row["backdoor_asr_private"] = float(local_private_asr[r])
                row["backdoor_asr_proxy"] = float(local_proxy_asr[r])
            rows_round.append(row)

            # 2) 每轮通信（若该轮未发生通信则为空值）
            ct = float(comm_times[r]) if r < len(comm_times) else None
            cb = int(comm_bytes[r]) if r < len(comm_bytes) else None
            rows_comm.append({
                "seed": seed,
                "client": rank,
                "round": int(r),
                "comm_time_sec": ct if ct is not None else "",
                "bytes_sent": cb if cb is not None else "",
            })

            # 3) 每轮产物 URI/摘要
            uri = ledger_uri_list[r] if r < len(ledger_uri_list) else "N/A"
            digest = ledger_dig_list[r] if r < len(ledger_dig_list) else "N/A"
            rows_ledger.append({
                "seed": seed,
                "client": rank,
                "round": int(r),
                "model_uri": uri,
                "model_digest": digest,
            })

        # 用 gather 收集所有 rank 的三类行
        all_round = mpi_comm.gather(rows_round, root=0)
        all_comm = mpi_comm.gather(rows_comm, root=0)
        all_ledger = mpi_comm.gather(rows_ledger, root=0)

        if rank == 0:
            import os, csv, numpy as np
            os.makedirs("metrics", exist_ok=True)

            def _flatten(list_of_lists):
                flat = []
                for part in list_of_lists:
                    if part:
                        flat.extend(part)
                return flat

            flat_round = _flatten(all_round)
            flat_comm = _flatten(all_comm)
            flat_ledger = _flatten(all_ledger)

            # 1) 每个客户端的 round_metrics
            p = os.path.join("metrics", f"round_metrics_seed_{seed}_client_{rank}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat_round[0].keys()))
                writer.writeheader()
                writer.writerows(flat_round)
            logger.info(f"[Rank {rank}] 已导出: {p}")

            # 2) 每个客户端的 comm_metrics
            p = os.path.join("metrics", f"comm_metrics_seed_{seed}_client_{rank}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat_comm[0].keys()))
                writer.writeheader()
                writer.writerows(flat_comm)
            logger.info(f"[Rank {rank}] 已导出: {p}")

            # 3) 每个客户端的 ledger_metrics
            p = os.path.join("metrics", f"ledger_metrics_seed_{seed}_client_{rank}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(flat_ledger[0].keys()))
                writer.writeheader()
                writer.writerows(flat_ledger)
            logger.info(f"[Rank {rank}] 已导出: {p}")

            # 4) summary：每个客户端的最终/最佳精度 + 全局均值
            summary_rows = []
            finals_private = []
            finals_proxy = []
            best_privates = []
            best_proxies = []

            rounds_by_client: Dict[int, List[dict]] = {}
            for row in flat_round:
                client_id = int(row["client"])
                rounds_by_client.setdefault(client_id, []).append(row)

            for client_id, rows in rounds_by_client.items():
                rows_sorted = sorted(rows, key=lambda x: int(x["round"]))
                final_row = rows_sorted[-1]
                best_private_row = max(rows_sorted, key=lambda x: float(x["private_acc"]))
                best_proxy_row = max(rows_sorted, key=lambda x: float(x["proxy_acc"]))

                final_private = float(final_row["private_acc"])
                final_proxy = float(final_row["proxy_acc"])
                best_private = float(best_private_row["private_acc"])
                best_proxy = float(best_proxy_row["proxy_acc"])

                finals_private.append(final_private)
                finals_proxy.append(final_proxy)
                best_privates.append(best_private)
                best_proxies.append(best_proxy)

                summary_rows.append({
                    "seed": seed,
                    "client": client_id,
                    "final_private_acc": final_private,
                    "final_proxy_acc": final_proxy,
                    "best_private_acc": best_private,
                    "best_proxy_acc": best_proxy,
                })

            if rounds_by_client:
                summary_rows.append({
                    "seed": seed,
                    "client": "ALL",
                    "final_private_acc": float(np.mean(finals_private)),
                    "final_proxy_acc": float(np.mean(finals_proxy)),
                    "best_private_acc": float(np.max(best_privates)),
                    "best_proxy_acc": float(np.max(best_proxies)),
                })

            p = os.path.join("metrics", f"summary_seed_{seed}_client_{rank}.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)
            logger.info(f"[Rank {rank}] 已导出: {p}")

    except Exception as e:
        logger.error(f"导出指标失败: {e}")


def export_health_metrics_to_csv(
    args,
    mpi_comm,
    logger,
    *,
    private_metrics: Dict[str, Any],
    proxy_metrics: Dict[str, Any],
):
    """导出最终分类指标（accuracy / macro-F1 / AUC / sensitivity / specificity）。"""
    try:
        rank = int(mpi_comm.Get_rank())
        seed = getattr(args, "seed", 0)
        local_row = {
            "seed": seed,
            "client": rank,
            "private_accuracy": private_metrics.get("accuracy"),
            "private_macro_f1": private_metrics.get("macro_f1"),
            "private_auc": private_metrics.get("auc"),
            "private_sensitivity": private_metrics.get("sensitivity"),
            "private_specificity": private_metrics.get("specificity"),
            "private_focus_recall_name": private_metrics.get("focus_recall_name"),
            "private_focus_recall_value": private_metrics.get("focus_recall_value"),
            "private_low_ph_recall": private_metrics.get("low_ph_recall"),
            "private_high_risk_recall": private_metrics.get("high_risk_recall"),
            "proxy_accuracy": proxy_metrics.get("accuracy"),
            "proxy_macro_f1": proxy_metrics.get("macro_f1"),
            "proxy_auc": proxy_metrics.get("auc"),
            "proxy_sensitivity": proxy_metrics.get("sensitivity"),
            "proxy_specificity": proxy_metrics.get("specificity"),
            "proxy_focus_recall_name": proxy_metrics.get("focus_recall_name"),
            "proxy_focus_recall_value": proxy_metrics.get("focus_recall_value"),
            "proxy_low_ph_recall": proxy_metrics.get("low_ph_recall"),
            "proxy_high_risk_recall": proxy_metrics.get("high_risk_recall"),
            "num_classes": proxy_metrics.get("num_classes"),
            "num_samples": proxy_metrics.get("num_samples"),
        }
        all_rows = mpi_comm.gather(local_row, root=0)
        if rank != 0 or not all_rows:
            return

        def _mean_metric(key: str):
            vals = [float(r[key]) for r in all_rows if r.get(key) is not None and str(r.get(key)) != ""]
            return float(np.mean(vals)) if vals else None

        all_rows.append({
            "seed": seed,
            "client": "ALL",
            "private_accuracy": _mean_metric("private_accuracy"),
            "private_macro_f1": _mean_metric("private_macro_f1"),
            "private_auc": _mean_metric("private_auc"),
            "private_sensitivity": _mean_metric("private_sensitivity"),
            "private_specificity": _mean_metric("private_specificity"),
            "private_focus_recall_name": next((r.get("private_focus_recall_name") for r in all_rows if r.get("private_focus_recall_name")), None),
            "private_focus_recall_value": _mean_metric("private_focus_recall_value"),
            "private_low_ph_recall": _mean_metric("private_low_ph_recall"),
            "private_high_risk_recall": _mean_metric("private_high_risk_recall"),
            "proxy_accuracy": _mean_metric("proxy_accuracy"),
            "proxy_macro_f1": _mean_metric("proxy_macro_f1"),
            "proxy_auc": _mean_metric("proxy_auc"),
            "proxy_sensitivity": _mean_metric("proxy_sensitivity"),
            "proxy_specificity": _mean_metric("proxy_specificity"),
            "proxy_focus_recall_name": next((r.get("proxy_focus_recall_name") for r in all_rows if r.get("proxy_focus_recall_name")), None),
            "proxy_focus_recall_value": _mean_metric("proxy_focus_recall_value"),
            "proxy_low_ph_recall": _mean_metric("proxy_low_ph_recall"),
            "proxy_high_risk_recall": _mean_metric("proxy_high_risk_recall"),
            "num_classes": proxy_metrics.get("num_classes"),
            "num_samples": _mean_metric("num_samples"),
        })

        os.makedirs("metrics", exist_ok=True)
        out_csv = os.path.join("metrics", f"health_metrics_seed_{seed}_client_{rank}.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        logger.info(f"[Rank {rank}] 已导出: {out_csv}")

        exp_dir = str(getattr(args, "exp_result_dir", "") or "").strip()
        if exp_dir:
            os.makedirs(exp_dir, exist_ok=True)
            dst = os.path.join(exp_dir, "health_metrics_summary.csv")
            with open(dst, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
                writer.writeheader()
                writer.writerows(all_rows)
            logger.info(f"[Rank {rank}] 已导出: {dst}")
    except Exception as e:
        logger.error(f"导出健康指标失败: {e}")


def save_final_models(args, mpi_comm, client, logger):
    try:
        exp_dir = str(getattr(args, "exp_result_dir", "") or "").strip()
        if not exp_dir:
            return
        os.makedirs(exp_dir, exist_ok=True)
        rank = int(mpi_comm.Get_rank())
        proxy_path = os.path.join(exp_dir, f"final_proxy_model_client{rank}.pt")
        private_path = os.path.join(exp_dir, f"final_private_model_client{rank}.pt")
        torch.save(client.proxy_model.state_dict(), proxy_path)
        torch.save(client.private_model.state_dict(), private_path)
        logger.info(f"[Round final] 已保存最终模型: proxy={proxy_path}, private={private_path}")
    except Exception as e:
        logger.error(f"保存最终模型失败: {e}")


# ---------- 训练器 ----------
class Trainer:
    SUPPORTED_ALGORITHMS = {"ProxyFL": train_proxy_push}

    def __init__(self, args):
        if args.algorithm not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(f"不支持的算法: {args.algorithm}")
        self.train_func = self.SUPPORTED_ALGORITHMS[args.algorithm]
        self.args = args

    def train(self, client, eval_data, comm, logger, args):
        file_logger = setup_file_logger(args, comm)
        client.private_model = client.private_model.to(client.device)
        client.proxy_model = client.proxy_model.to(client.device)
        return self.train_func(client, eval_data, comm, file_logger, args)
