<!--
  Witness Schema Overview

  本文档描述当前训练脚本（trainer.py）在 model/proof 目录下导出的主要 JSON/ONNX 产物。
  这些文件为后续 Halo2 电路（训练 / 推理 / 互学习 / DP）提供原始 witness。
-->

# Witness Schema 概览

## 1. 模型及推理相关

| 文件 | 路径示例 | 关键字段 | 说明 |
|------|----------|----------|------|
| `model_client{rank}_round{r}.onnx` | `model/proof/model_client0_round0.onnx` | ONNX graph | 代理模型结构（源自 `model.py` 中选定的 `proxy_model_type`）。 |
| `input_client{rank}_round{r}.json` | `model/proof/input_client0_round0.json` | `{"input_data": [...float...]}` | 单样本输入（展平后写入 JSON）。 |
| `calibration_client{rank}_round{r}.json` | | `[[...], ...]` | 最多 8 条校准样本，每条均与输入同形状。 |
| `teacher_logits_client{rank}_round{r}.json` | | `{"logits": [...float...]}` | 私有模型前向输出。 |
| `dp_noise_client{rank}_round{r}.json` | | `{"noise": [...float...]}` | DP 注入噪声。 |
| `noisy_logits_client{rank}_round{r}.json` | | `{"logits": [...float...]}` | 学生 logits 加噪后的结果。 |
| `inference_client{rank}_round{r}.json` | | `{"inputs": [...], "outputs": [...], "weight_scale": 10000}` | 推理电路 witness：记录输入/输出张量及 `weight_scale`（默认为 `PROXYZK_WEIGHT_SCALE`）。 |
| `mutual_client{rank}_round{r}.json` | | `{"model_a": [...], "model_b": [...]}` | 互学习 witness（教师 / 学生 logits）。 |
| `dp_client{rank}_round{r}.json` | | `{"original": [...], "noise": [...], "noisy": [...]}` | DP 证明 witness：原始 logits、噪声向量、加噪结果。 |

### 1.1 推理层级新增字段（tile witness）

自 `v2` Witness 起，任意 `layers[]` 条目都可以包含可选的 tile 元数据：

- `tile_outputs`: Conv/大算子自动切片后写入的数组，每个元素包含 `tile_id / tile_index / grid_row / grid_col / row_range / col_range / tile_shape / output / raw_output / selected_indices / slice`。`output` 为量化整数，Rust 端会结合 `quant_scale` 还原成 `Fp`；`slice` 记录 `(batch, channel, row, col)` 四个维度的全局范围（闭区间 `[start,end)`）。
- `tile_outputs[*].im2col`: 当设置 `PROXYZK_TILE_PRESET` / `PROXYZK_CONV_TILE_*` 时，会额外落地 `{"rows": kernel×channels, "cols": tile_h×tile_w, "data": [...]}` 结构，记录该 tile 的 im2col 矩阵（列主序）；Rust 端会直接把这些向量送入 Halo2 中的矩阵乘验证，不再在电路里重复展开 padding/stride。
- `attrs.tile_plan`: Python witness 写入的切片规划（高度/宽度/步长/是否重叠等），Rust 端会解析为 `LayerTilePlan`，进而写入 StageSpec/StageHash 以便 CLI & Nova driver 对齐 tile 粒度。

启用方式：设置 `PROXYZK_CONV_TILE[_H|_W]` / `PROXYZK_TILE_SIZE` / `PROXYZK_TILE_STRIDE[_H|_W]` 或 `PROXYZK_TILE_LAYERS=conv1,conv2` 等环境变量，`onnx_witness_generator.py` 即会对匹配的 Conv 层产出 `tile_outputs` 并在 StageSpec 中记录 `tile_plan`。其它算子保持兼容，字段缺省即沿用逐层 witness。

## 2. 训练证明相关

| 文件 | 关键字段 | 描述 |
|------|----------|------|
| `round_{r}_client_{k}_weights_old.json` | `{"weights": [...float...]}` | 训练前权重。 |
| `round_{r}_client_{k}_weights_new.json` | `{"weights": [...float...]}` | 训练后权重。 |
| `round_{r}_client_{k}_gradients.json` | `{"gradients": [...float...], "learning_rate": float, "optimizer": str, "momentum": float, "use_private_sgd": bool, "noise_multiplier": float, "source": str}` | 梯度与优化器/DP 元信息（浮点）。 |
| `round_{r}_client_{k}_training_witness.json` | 见下表 | 定点量化后的训练 witness。 |
| `round_{r}_client_{k}_quant_meta.json` | 见下表 | 量化元数据（统计信息、scale）。 |
| `round_{r}_client_{k}_relu_table.json` | 见下表 | ReLU / Softmax 查表配置。 |
| `round_{r}_client_{k}_message.json` | `{"from_rank":..., "to_rank":..., "round":..., "data_hash":..., ...}` | MPI 消息日志（链式通信）。 |

### 2.1 `training_witness.json`

```jsonc
{
  "version": 1,
  "scale_tag": "default",
  "precision_bits": 16,
  "weights_before": [123, ...],          // QuantConfig.scale 缩放后的整数
  "weights_after": [ ... ],
  "gradients": [ ... ],
  "learning_rate": 512,                  // 同上，按 scale 缩放
  "layer_params": [
    {
      "name": "proxy_model.layer.weight",
      "shape": [out_dim, in_dim],
      "values": [ ... ],                 // 量化后的整数
      "scale_tag": "default"
    },
    ...
  ],
  "activations_final": [ ... ],          // 学生模型最终激活（量化）
  "softmax_outputs": {
    "student": [ ... ],                  // Softmax 概率（量化，softmax_scale）
    "teacher": [ ... ],
    "temperature": 1.0,
    "log_student": [ ... ],              // ln(prob) 量化，log_scale
    "log_teacher": [ ... ],
    "log_scale": 4096
  },
  "layer_states": [
    {
      "name": "proxy_model.layer1",
      "type": "Linear",
      "input_shape": [...],
      "output_shape": [...],
      "scale_tag": "default",
      "input": [ ... ],                  // 量化后的逐层输入
      "output": [ ... ]                  // 量化后的逐层输出
    },
    {
      "name": "proxy_model.relu1",
      "type": "ReLU",
      "input_shape": [...],
      "output_shape": [...],
      "input": [ ... ],
      "output": [ ... ]
    },
    ...
  ],
  "labels": {
    "raw": [target_class],               // 原始标签（整数）
    "quantized": [ ... ]                 // 同权重 scale 量化
  },
  "mse_loss": {
    "scaled": 42,                        // MSE 量化值（loss_scale）
    "float": 0.041
  },
  "kl_loss": {
    "scaled": 37,
    "float": 0.032
  },
  "scales": {
    "weights": 1024,
    "activations": 1024,
    "softmax": 4096,
    "loss": 4096,
    "log": 4096
  },
  "round_trace": {
    "round_idx": 12,
    "source_round": 11,
    "freshness_timestamp_unix": 1710000000,
    "freshness_ttl_secs": 3600,
    "max_staleness_rounds": 2,
    "epsilon_total": 1.23,
    "delta_total": 1e-5,
    "steps": [
      {
        "step_idx": 0,
        "batch": {"batch_id": 7, "sample_count": 32, "data_digest_hex": "..."},
        "weights_before_digest_hex": "...",
        "gradients_digest_hex": "...",
        "optimizer_kind": "adam",
        "momentum_prev_digest_hex": "...",
        "momentum_next_digest_hex": "...",
        "variance_prev_digest_hex": "...",
        "variance_next_digest_hex": "...",
        "grad_norm": 3.21,
        "clipped_grad_norm": 1.0,
        "clip_bound": 1.0,
        "noise_norm": 0.35,
        "noisy_grad_norm": 1.35,
        "epsilon_step": 0.04,
        "delta_step": 1e-7,
        "epsilon_accum": 0.04,
        "delta_accum": 1e-7,
        "weights_after_digest_hex": "...",
        "transition_commitment_hex": "..."
      }
    ],
    "root_commitment_hex": "..."
  }
}
```

### 2.1.1 `round_trace` 语义绑定要点

- `step_idx` 必须连续（0..n-1）。
- `weights_before_digest_hex/weights_after_digest_hex` 必须形成链式连续。
- `optimizer_kind` 支持 `sgd/momentum/adam`；`momentum/adam` 必须提供对应 state digest（`adam` 还需 variance）。
- DP-SGD 路径建议提供：
  - clipping: `grad_norm / clipped_grad_norm / clip_bound`
  - noise: `noise_norm / noisy_grad_norm`
  - accountant: `epsilon_step/delta_step + epsilon_accum/delta_accum`
- `transition_commitment_hex` 和 `root_commitment_hex` 用于 step 级/round 级绑定（Poseidon 域分离）。

### 2.2 `quant_meta.json`

```jsonc
{
  "version": 1,
  "scale_tag": "default",
  "scales": {
    "default": {
      "scale": 1024,
      "range": [-32768, 32767],
      "precision_bits": 16
    }
  },
  "tensors": {
    "weights_before": { "scale_tag": "default", "length": N, "min": ..., "max": ..., "saturated": 0 },
    "layer::proxy_model.layer.weight": { ... },
    "softmax_student": { "scale_tag": "default", "length": C, ... },
    "mse_loss": { "scale_tag": "default", "length": 1, ... },
    "layer_state::proxy_model.layer.input": { ... },
    "layer_state::proxy_model.layer.output": { ... },
    ...
  }
}
```

### 2.3 `relu_table.json`

```jsonc
{
  "version": 1,
  "scale": 1024,
  "min_input": -32768,
  "max_input": 32767,
  "softmax_lookup": {
    "input_scale": 4096,
    "exp_scale": 4096,
    "precision_bits": 18,
    "range": [-32768, 32767]
  },
  "log_lookup": {
    "min_input": 1,
    "max_input": 65536,
    "input_scale": 4096,
    "log_scale": 4096
  }
}
```

## 3. 隐私预算 / DP 辅助

| 文件 | 关键字段 | 说明 |
|------|----------|------|
| `privacy_trace_full.json` | `parameters`, `rdp_analysis`, `per_round_budget`, `result` | 由 `privacy_utils.check_privacy_with_trace` 生成，记录 DP-SGD 的 (ε, δ) 轨迹。 |
| 由 `privacy_utils.compute_noise_parameters` 计算的 `noise_params` | 包含噪声机制、σ、3σ/6σ 区间等 | 可作为 DP 电路验证噪声区间的参考。 |

---

该 schema 为后续 Halo2 电路/流水线实现提供统一约束。若扩展到逐层独立 scale，可在 `quant_meta.json` 的 `scales` 字典中增加新的 `scale_tag` 并在 `layer_params` 中引用。
