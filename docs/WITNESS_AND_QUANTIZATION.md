# Witness & Quantization Specification (Draft)

本草案定义了后续在 Python 端导出、Rust 端消费的定点化（量化）策略与 witness 文件格式。当前仅提供设计说明，后续实现各个模块时需遵循本规格。

## 1. 量化原则

| 项目 | 说明 |
| --- | --- |
| 量化类型 | 定点整数（Signed fixed-point）。 |
| 缩放因子 `S` | 默认取 `S = 2^10 = 1024`，可通过环境变量 `PROXYZK_QUANT_SCALE` 覆盖。 |
| 表示范围 | 训练/推理张量会限制在 `[-2^15, 2^15)`（量化前的实数），量化后落在 32bit 有符号整型。 |
| 溢出策略 | 若绝对值超过范围，裁剪到边界并记录 overflow 标志。 |
| 反量化 | 在验证端将有限域元素转换回 `value / S` 以供日志参考。 |

注意：Rust 端增强电路与 Python witness 生成器都会读取 `PROXYZK_QUANT_SCALE`，确保证明与 witness 的缩放因子一致。

`trainer.py` 后续会：

1. 在每轮导出时写入 `quant_meta.json`，包含 `scale`, `range`, `overflow_flags` 等元数据；
2. 对输入、权重、梯度、logits 等张量按上述策略量化，并保留裁剪前后的差异统计；
3. 生成 ONNX 时同步记录缩放因子（便于 Rust 端加载模型权重时恢复定点格式）。

## 2. Witness 文件约定（草案）

目录以 `model/proof/` 为例：

| 文件 | 内容 | 关键字段 |
| --- | --- | --- |
| `quant_meta.json` | 量化元数据 | `scale`, `range`, `overflow_count`, `version` |
| `input_client{c}_round{r}.json` | 量化后的输入张量（Flatten） | `shape`, `values`（整型数组） |
| `weights_old/new.json` | 各层定点权重 | `layer_name`, `shape`, `values` |
| `gradients.json` | 定点梯度 | `layer_name`, `shape`, `values` |
| `inference/mutual/dp witness` | 同步记录 `scale` 与各自所需张量 | 见 `docs/PROOFS_OVERVIEW.md` 8.1~8.4 |

所有数组字段均使用整型（字符串形式亦可，取决于序列化需要）以避免 JSON 精度丢失。

## 3. 训练 witness 结构（forward + loss + 梯度）

`round_{r}_client_{c}_training_witness.json` 现在承担完整的前向/损失/梯度数据。主要字段：

| 字段 | 说明 |
| --- | --- |
| `weights_before/after` | 展平后的定点权重，长度等于模型参数个数。 |
| `gradients` | 与权重同维度的定点梯度。 |
| `learning_rate` | 量化后的标量，乘以 `scales.weights`。 |
| `layer_params[]` | 每个 `nn.Module` 参数（`name/shape/values`），用于在线性层约束中还原矩阵。 |
| `layer_states[]` | 前向跟踪的输入/输出，每个元素现在包含 `name/type/input_shape/output_shape/input/output/raw_input/raw_output/selected_indices/attrs/tile_outputs`；输入/输出用于 Halo2 算子约束，其余字段用于 Poseidon 哈希和 tile 切分。 |
| `activations_final` | 最后一层激活向量（量化），用于 cross-check。 |
| `softmax_outputs` | 软概率、log 概率、batch_size、class_count、温度等，提供损失/互学习约束。 |
| `mse_loss` / `kl_loss` | 量化后的损失值（`scaled` + `float` 备用）。 |
| `labels` | 当前样本标签，含原始与量化值。 |
| `scales` | 训练各张量的缩放因子（weights/activations/softmax/loss/log）。 |

`layer_states[]` 的新字段含义：

- `raw_input` / `raw_output`：保存未缩放的整型 witness，便于在 Poseidon 哈希前与 Python 端调试输出进行对比；若为空则默认回落到 `input` / `output`。
- `selected_indices`：池化/Conv replay 等算子所需的索引缓存。
- `attrs`：JSON map，承载每层额外的元信息，例如 `tile_plan`、激活类型或 shape metadata。
- `tile_outputs[]`：当 `onnx_witness_generator.py` 启用 `PROXYZK_CONV_TILE_*`（或 `PROXYZK_TILE_LAYERS=conv1,...`）时写入的切片数组，每个条目包含 `tile_id/tile_index/grid_row/grid_col/row_range/col_range/tile_shape/output/raw_output/selected_indices/slice`。Rust 端将结合 `scales.activations` 反量化到 `LayerStateData.tile_outputs`，并在 StageWitness 构造阶段据此裁剪输入/输出张量。

例如：

```jsonc
{
  "name": "conv1",
  "type": "Conv",
  "input_shape": [1, 64, 56, 56],
  "output_shape": [1, 128, 28, 28],
  "input": [...],
  "output": [...],
  "tile_outputs": [
    {
      "tile_index": 0,
      "row_range": [0, 7],
      "col_range": [0, 7],
      "tile_shape": [1, 128, 7, 7],
      "output": [...],
      "slice": {"batch": [0, 1], "channel": [0, 128], "row": [0, 7], "col": [0, 7]}
    }
  ]
}
```

StageSpec v2 会为上述 tile 自动生成独立的 `StageChunk`，Rust CLI 在读入 `.stage_hash.json` 时也会把 `tile` 元数据写入 `StageHashIo`，从而实现在 Nova/递归阶段按 tile 验证链路。

配套的 `round_{r}_client_{c}_relu_table.json` 记录了 Lookup 信息：

```jsonc
{
  "version": 1,
  "scale": 1024,
  "relu_lut": ".../relu_table.json",
  "relu_layer_ranges": [{"layer": "relu1", "min": -512, "max": 4096}],
  "log_lookup": {"min_input": 1, "max_input": 4096, "input_scale": 1024, "log_scale": 2048}
}
```

Rust 侧 `ForwardWitness::from_training_witness_with_meta` 会读取这些字段、重建线性层输出、检查 `softmax`/`MSE` 与查表一致，并最终交给 Halo2 电路。若缺少 `softmax_outputs` 或查表信息，CLI 将拒绝进入增强训练电路。

## 4. 推理 witness（Inference）

推理 witness 与训练类似，但只保留前向层状态和模型输入/输出：

推理电路会为 Sigmoid/Tanh/GELU 等激活层加载查找表。可通过环境变量 `PROXYZK_ACTIVATION_LUT_HALF_RANGE`（默认 4096，即输入范围 `[-4096, 4095]`）控制查表大小；若 witness 中出现更大输入，Rust 端会自动扩展到覆盖范围（上限 `32768`）。

```jsonc
{
  "version": 1,
  "scale_tag": "default",
  "precision_bits": 16,
  "quant_scale": 1024,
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
  "lookup_meta": "path/to/round_0_client_0_relu_table.json",
  "quant_meta": "path/to/round_0_client_0_quant_meta.json"
}
```

Rust 端可通过 `InferenceWitness::from_paths(model.onnx, witness.json, quant_meta, lookup_meta)` 解析并校验层结构、量化长度和查表路径；该函数会返回 `ProxyLayer` 列表及每层的 `source_layers` 信息，供 Halo2 电路重建线性/激活连接关系。

运行 CLI 示例：

```bash
proxyzk inference \
  --params params/trusted_setup.bin \
  --model model/exported_model.onnx \
  --witness proof/round_0_client_0_inference.json \
  --lookup-meta proof/round_0_client_0_relu_table.json
```

- 未提供 `--basic-inference` 时，默认启用 `InferenceEnhancedCircuit`：线性层逐项乘加、ReLU/Softmax 查表校验，并同时绑定 `model_output` 全量向量 + Poseidon hash 两个公共输入；
- `lookup_meta` 中必须提供 `softmax_lut` 或 `softmax_lookup`，电路会强制 `Σ exp(logit_i)` 与 `softmax` 输出一致（输出向量必须归一化为 1）；
- 指定 `--basic-inference` 可回退到旧的 `input == output` 验证，仅用于调试或占位场景。

## 5. Rust 端消费流程（计划）

1. `quant_meta.json` 作为入口，读取缩放因子与裁剪信息；
2. 在构造 Halo2 witness 前，将整型数据转换为有限域元素：`Fp::from(value as i64)`；
3. 查表使用量化后的整数。例如 ReLU 表（`ReluTable`）的输入/输出均为整数乘以 `S`；
4. 证明结束后，可将公共输出（例如 logits、loss）按 `1/S` 反量化输出到日志，方便审计。

目前 `src/utils/quantization.rs` 提供了基础的 `QuantMetadata` 与 `to_field` 工具，可在后续实现中扩展裁剪、溢出统计等逻辑。

## 6. TODO 列表

- [ ] `trainer.py` 接入量化流程并生成 `quant_meta.json`；
- [x] Rust CLI 校验前向 witness/查表（`ForwardWitness`），缺失时拒绝生成增强版训练证明；
- [ ] 为常用算子（Linear、Conv、ReLU、Softmax）分别编写定点化单元测试；
- [ ] 将本草案与 `docs/PROOFS_OVERVIEW.md` 结合，随实现进度更新。

> 本文档会随着实现迭代而补充，确保所有参与者了解 witness 数据的格式与量化细节。
