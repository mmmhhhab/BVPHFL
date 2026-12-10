# mutual_enhanced 示例

`examples/mutual_enhanced/` 目录提供了一套最小化的互学习增强证明输入：

```
examples/mutual_enhanced/
├── lookup_meta.json    # ReLU / Log LUT 元信息
├── log_lut.json        # Log 查表
├── relu_lut.json       # ReLU 查表
├── mutual_witness.json # CLI --witness 输入 (model_a / model_b)
└── training_witness.json # CLI --training-witness 输入，含 softmax/logits/层状态
```

## 如何运行

```
proxyzk mutual \
  --params params/trusted_setup.bin \
  --witness examples/mutual_enhanced/mutual_witness.json \
  --training-witness examples/mutual_enhanced/training_witness.json \
  --lookup-meta examples/mutual_enhanced/lookup_meta.json \
  --force-enhanced \
  --output proofs/mutual_enhanced.proof
```

- `--force-enhanced` 打开 KL 约束；
- `--training-witness` / `--lookup-meta` 会写入 `.proof` 的 `source.training_witness` / `source.lookup_meta` 字段，`LeafVerifier` 将据此重新验证真实 KL 计算；
- `mutual_enhanced` 目前不导出额外公共输入（后续可在 `kl_total` 等值上扩展）。

生成的 `.proof` 可以直接被 `RecursiveZKAggregator` 聚合，聚合器会自动加载 `training_witness` / `lookup_meta` 并执行真实验证。

## StageHash 记录

互学习 CLI 与推理/训练命令保持一致，会在 `stage_hash_records/` 下写入单个 `stage00_hash.json`：

```jsonc
{
  "stage_index": 0,
  "stage_name": "mutual_learning::student_logits",
  "layer_range": [0, 1],
  "hash_chain": {
    "chain_in": {...},
    "chain_out": {...},
    "layers": [
      {"layer": "mutual::basic::model_a", "output": {...}},
      ...
    ]
  }
}
```

- `chain_in/chain_out` 用于与推理阶段或 Nova 聚合器的其他阶段衔接；`layers[]` 记录了模型 A/B 及更新后的 Poseidon 承诺，方便调试。
- 若只验证互学习阶段，可执行 `proxyzk stage-hash verify --dir proofs/.../stage_hash_records`（或调用 `stage_spec_utils.py verify-stage-hash`）检查链口是否自洽。
- 当互学习 proof 被纳入 Nova/递归流程时，driver 会直接消费上述 `.stage_hash.json`，因此无需在 StageSpec 里维护旧的 `chain_links` 字段。
