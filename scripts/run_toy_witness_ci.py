#!/usr/bin/env python3
"""最小化集成测试：同时验证 FX witness 与 ORT witness 的对齐。"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from onnx_export_utils import (
    export_model_to_onnx,
    export_inference_witness_enhanced,
    extract_onnx_node_attrs,
)
from onnx_witness_generator import generate_onnx_witness


class ToyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(8, 8, kernel_size=1)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 4 * 4, 10)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x


def compare_layers(fx_path: Path, ort_path: Path) -> bool:
    fx_layers = json.loads(fx_path.read_text()).get("layers", [])
    ort_layers = json.loads(ort_path.read_text()).get("layers", [])
    if len(fx_layers) != len(ort_layers):
        print(f"层数不一致: FX={len(fx_layers)} ORT={len(ort_layers)}")
        return False
    for idx, (fx_layer, ort_layer) in enumerate(zip(fx_layers, ort_layers)):
        if fx_layer.get("type") != ort_layer.get("type"):
            print(f"idx={idx} 类型不匹配: FX={fx_layer['type']} vs ORT={ort_layer['type']}")
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Toy witness CI")
    parser.add_argument("--quant-scale", type=int, default=1024)
    args = parser.parse_args()

    # Toy 模型仅用于对齐检查，不需要 chunk/patch，强制关闭相关自动化
    os.environ.setdefault("PROXYZK_ENABLE_CHUNK_LAYERS", "0")
    os.environ.setdefault("PROXYZK_AUTO_CONV_CHUNK", "0")
    os.environ.setdefault("PROXYZK_AUTO_LINEAR_CHUNK", "0")

    device = torch.device("cpu")
    model = ToyNet().to(device).eval()
    dummy = torch.randn(1, 3, 8, 8, device=device)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        onnx_path = tmp / "toy.onnx"
        export_model_to_onnx(model, dummy, str(onnx_path), logger=None, opset=13)
        onnx_nodes = extract_onnx_node_attrs(str(onnx_path))
        target_layers = len(onnx_nodes)

        fx_path = tmp / "witness_fx.json"
        export_inference_witness_enhanced(
            model=model,
            input_data=dummy,
            target_layers=target_layers,
            witness_path=str(fx_path),
            logger=None,
            quant_scale=args.quant_scale,
            onnx_nodes=onnx_nodes,
            use_fx=True,
        )

        ort_path = tmp / "witness_ort.json"
        data_np = dummy.detach().cpu().numpy()
        generate_onnx_witness(str(onnx_path), data_np, str(ort_path), quant_scale=args.quant_scale)

        if compare_layers(fx_path, ort_path):
            print("Toy 模型 FX/ORT witness 完全对齐 ✅")
        else:
            raise SystemExit("Toy witness 对齐失败")


if __name__ == "__main__":
    main()
