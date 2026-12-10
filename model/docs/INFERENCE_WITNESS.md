# Inference Witness Format

```jsonc
{
  "version": 1,
  "scale_tag": "default",
  "precision_bits": 16,
  "layers": [
    {"name": "fc1", "type": "Linear", "input_shape": [1, 4], "output_shape": [1, 8], "input": [...], "output": [...]},
    {"name": "relu1", "type": "ReLU", ...},
    ...
  ],
  "model_input": {
    "shape": [1, 4],
    "float": [...],
    "quantized": [...]
  },
  "model_output": {
    "length": 8,
    "float": [...],
    "quantized": [...]
  },
  "lookup_meta": "round_0_client_0_relu_table.json",
  "quant_meta": "round_0_client_0_quant_meta.json"
}
```

- `layers[]`: capture_forward_trace 导出的逐层输入/输出（量化整数）。
- `model_input` / `model_output`: 原始 & 量化后的向量，用于绑定公共输入。
- `lookup_meta` / `quant_meta`: 指向同目录的查表/量化说明文件。
- Rust 端可通过 `InferenceWitness::from_paths(model.onnx, witness.json, quant_meta, lookup_meta)` 解析并校验层结构、量化长度和查表路径，与 `ProxyLayer` 完整对齐后用于构建推理电路。

## CLI & 示例

```bash
proxyzk inference \
  --params params/trusted_setup.bin \
  --model examples/inference_mlp/artifacts/model.onnx \
  --witness examples/inference_mlp/artifacts/inference_witness.json \
  --lookup-meta examples/inference_mlp/artifacts/softmax_meta.json \
  --output examples/inference_mlp/artifacts/proof.json
```

- 未提供 `--basic-inference` 时，默认启用 `InferenceEnhancedCircuit`，逐层约束 Linear / ReLU / Softmax，并把 `model_output` 向量 + Poseidon hash 作为公共输入；
- 指定 `--basic-inference` 可回退到旧的 `input == output` 占位模式，仅用于调试；
- `scripts/run_inference_fixture.sh` 会自动调用 `cargo run --example inference_mlp` 生成最小 ONNX + witness，再执行一次完整的 `proxyzk inference`，输出 `.proof`（`circuit_variant = "inference_enhanced"`，并包含 `vk_hash_hex`、`params_k`）。
