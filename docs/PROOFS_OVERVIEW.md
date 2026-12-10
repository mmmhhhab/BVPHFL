# ProxyZK 证明实现概览

本文档总结当前仓库中四类核心证明（训练、推理、互学习、差分隐私）的实现方式，说明在 Halo2 电路中使用的组件/查找表情况，并列出仍待完善的功能。

## 1. 训练证明（Training Proof）

- **输入来源**：
  - `round_{r}_client_{c}_training_witness.json`（包含前向层状态、softmax/logits、loss、梯度、量化信息）；
  - `round_{r}_client_{c}_{weights_old, gradients, weights_new}.json` 仍保留以兼容旧流水线；
  - `round_{r}_client_{c}_relu_table.json`（查表元信息 + ReLU / log LUT）。
- **电路位置**：`src/circuits/proofs/training_enhanced.rs`。
- **约束逻辑**：
  1. **线性层**：基于 witness 中的 `layer_params` / `layer_states` 逐层重建 `y = Wx + b`，并通过 ReLU 查表校验激活；
  2. **损失**：使用 softmax/logits 计算 MSE（未来扩展 KL），对照 `softmax_outputs` 和 `mse_loss`；
  3. **梯度 + SGD 更新**：约束 `w_new = w_old - lr * grad`，公共输入绑定最终权重；
  4. **查表**：ReLU/Log LUT 通过 `LookupTableMeta` 自动加载，缺失则拒绝生成增强版证明。
  5. **整数刻度**：当 `PROXYZK_CONV_INTEGER_MODE=1` 时，线性层会额外填充 `acc_int`/`bias_int` 列，并使用 `PROXYZK_WEIGHT_SCALE`（默认为 `10_000`）验证整数累加与 witness `raw_output` 一致。
- **CLI 行为**：`proxyzk train` 默认要求提供 `--training-witness`（除非显式 `--disable-enhanced`，这将退回旧占位电路）。`
- **MockProver**：`ForwardWitness` 会在进入 Halo2 前先校正 witness（若层输出与权重不符），并将关键信息写入日志。

## 2. 推理证明（Inference Proof）

- **输入来源**：
  - `model.onnx`（由 `ml_ops/onnx.rs` 解析成 `ProxyLayer`，携带每层算子、权重、上游引用）；
  - `inference_client{c}_round{r}.json`（`InferenceWitness`：逐层量化 witness、`model_input`/`model_output`、lookup/quant meta 路径，并记录 `weight_scale`）；
  - `round_{r}_client_{c}_relu_table.json`（ReLU/Softmax/Log 查表元信息，可嵌入或通过 CLI 提供）。
- **电路位置**：
  - `src/circuits/proofs/inference_enhanced.rs`：默认启用的增强推理电路，逐层复用 `forward::assign_linear_layers/assign_relu_layers` 约束；
  - `src/circuits/proofs/inference.rs`：仅在 `--basic-inference` 下使用的兼容占位电路（`input == output`）。
- **约束逻辑（增强版）**：
  1. 读取 `ProxyLayer` + witness，校验每层名称/类型/维度，补齐 `LinearLayerData` / `ReluLayerData`；
 2. 线性层：`y = Wx + b`，源数据从上游层拷贝（首层绑定到 `model_input` 锚点）；
 3. ReLU：通过 `ReluTable` 查表验证激活输出，并在 Region 内实时累加 Poseidon 哈希，最终将哈希单元写入 `StageContext` 的哈希槽；
  4. Softmax：查表获取 `exp(logit)`，约束 `Σ exp = 1 / sum_inv` 且 `prob_i = exp_i * sum_inv`，并强制 Softmax 层输出可继续作为上游输入；
  5. 公共输入包含两列：`model_output` 全量向量 + Poseidon-like hash（`Σ out_i^5`），便于上层只取 hash 即可验证，后续可切换为真正 Poseidon/Keccak；
  6. 查表加载优先读取 `lookup_meta` 中的 `relu_lut` / `softmax_lut`，缺失时对 ReLU fallback 到 witness 中记录的 min/max（Softmax 必须提供 lut 或范围信息）。
  7. **统一刻度**：线性/卷积/池化等整数路径全部读取 `PROXYZK_WEIGHT_SCALE`（同 witness `weight_scale`），使用 `acc_int + bias_int * scale = raw` 约束替换旧的 `quant_scale * quant = raw` 检查，保证整数累加在 Halo2 中被直接验证。
- **CLI 行为**：`proxyzk inference --params params.bin --model model.onnx --witness proof/inference.json [--lookup-meta relu_meta.json]` 默认走增强电路；若确需旧行为需显式 `--basic-inference`。
- **示例测试**：`cargo test --test inference_fixture --features onnx_support` 会即时生成一个 2→Softmax 的 ONNX/witness fixture 并跑 MockProver，CI 可直接复用该用例验证管线。

## 3. 互学习证明（Mutual Proof）

- **输入来源**：`mutual_client{c}_round{r}.json`（包含 `model_a` 和 `model_b`，分别对应 teacher/noisy logits）。
- **电路位置**：`src/circuits/proofs/mutual_learning.rs`。
- **约束逻辑**：
  - 当前占位约束：`updated_a = model_a + model_b`、`updated_b = model_b + model_a`；证明生成后输出 `model_a` 作为公共输入。
- **查找表**：未使用 lookup table。
- **后续可扩展**：用真实的 KL 散度或 distillation 约束替换占位逻辑。

## 4. 差分隐私证明（DP Proof）

- **输入来源**：`dp_client{c}_round{r}.json`（`original`, `noise`, `noisy`, `epsilon_*`, `delta`, `delta_bound`, `noise_bound` 等字段；由 `trainer.py` 输出时即写入 `delta_bound`，避免 CLI 重复推导）。
- **电路位置**：`src/circuits/proofs/dp.rs`。
- **约束逻辑（增强版）**：
  1. **噪声叠加**：逐元素约束 `noisy = original + noise`；若 witness 提供的 `noisy` 不匹配，CLI 会警告并使用计算值。
  2. **噪声区间**：验证 `noise^2 + slack = noise_bound^2`，其中 `noise_bound` 来自 witness / DP 配置，`slack >= 0` 由 Python 预计算。
  3. **ε/δ 累积**：使用 `bound - accum - slack = 0` + `slack ∈ [0, 2^32)` 的方式实现真正不等式（需将预算编码为非负整数；默认 `budget_scale=1_000_000`，Python 会同时导出 `*_int` 字段）。
  4. **噪声承诺**：对 `noise` 序列应用 Poseidon-like `Σ x^5`，公共输入保存该承诺（`.proof` 中的 `noise_commitment_hex`）。
- **公共输入 / .proof Schema**：
  - `public_inputs_hex = [ epsilon_int_hex, epsilon_bound_int_hex, delta_int_hex, delta_bound_int_hex, noise_commitment_hex, seed_hash_hex ]`；
  - 附带 `delta_bound`, `delta_bound_hex`, `noise_bound_hex`, `noise_commitment_hex`，便于链上/聚合器识别；
  - `trainer.py` / `proxyzk dp` 会在 witness 中写入 `delta_bound`，Fallback 逻辑仅在缺失字段时启用。
- **扩展字段**：Python 端已预留 `noise_seed`、`sigma_lookup` 字段（默认可空），后续若在 DP 电路内验证 PRF/查表，可直接加载这些元数据。
- **查找表**：仍未引入（后续可通过 LUT/PRF 证明噪声来源）。

## 5. 递归聚合（Recursive Aggregation）

- **实现位置**：`src/circuits/aggregation/recursive_zk.rs`。
- **最新流程**：
  1. 解析 `.proof`，提取 `proof_hex`、`public_inputs_hex`、`vk_hash_hex` 及 `source` 中的输入/params/witness 路径。若 witness 可访问，则计算 `witness_digest_hex = Sha256(witness.json)`。
  2. 生成叶子承诺：`leaf_commitment = Poseidon(domain_leaf, Hash(proof), Hash(inputs), Hash(meta), witness_digest)`，并将 `leaf_commitment_hex`、`witness_digest_hex`、`witness_path`、`params_path` 一同写入 `.aggregate.json`。
  3. **LeafVerifier**：目前已对 `training`/`training_enhanced` 证明启用真实验证。聚合器会重新加载权重/梯度/训练 witness，构造相应 Halo2 电路，运行 `keygen_vk` + `verify_proof`，并校验 `vk_hash_hex`。其他电路类型暂时回退到哈希校验（运行时会显示警告）。
  4. 父节点承诺：使用标准 Poseidon 参数（`utils/poseidon_params.rs` + `poseidon_native.rs` + `poseidon_gadget.rs`），并在 `.aggregate.json` 的 `layers[]` 中记录 `node_type = "poseidon_parent"`。
  5. 聚合电路仍通过 `MockProver` 自检，输出的 `root_hex` 可由 `proxyzk aggregate --verify` 重放验证。
- **完整递归 SNARK（实验开关）**：
  - 编译：`cargo build --release --features recursive_snark`
  - 命令：`proxyzk aggregate --full-recursive --params ... --proof ... --output ...`
  - 当前约束：仅支持 `inference_basic` 且 leaf proof 的 `transcript=poseidon`。
  - 该模式包含：
    - leaf verifier circuit（单叶子 in-circuit 验证）；
    - parent verifier circuit（二叉树逐层验证）；
    - 父层公开输入绑定：`[accumulator_limbs || flatten(child_public_inputs)]`。
  - 即该模式是“证明验证证明”的递归链路，而不只是 commitment/Merkle 风格管理。
- **Schema 更新**：
  - `leaves[]` 增加 `leaf_commitment_hex`（兼容旧字段 `value_hex`）、`witness_digest_hex`、`witness_path`、`params_path`。
  - 针对 DP 证明，`leaves[]` 还会输出 `noise_commitment_hex`、`delta_bound`、`delta_bound_hex`，链上侧可直接读取 ε/δ。
  - `layers[]` 增加 `node_type`，默认为 `poseidon_parent`。
- **查找表**：未使用。

## 6. 尚未完善的部分

1. **训练电路的真实约束**：目前仅验证梯度更新方程，还未覆盖模型推理、损失函数或 batch 逻辑。
2. **推理/互学习电路的占位性质**：
   - 推理电路只校验输入=输出，尚未验证真正的模型计算。
   - 互学习电路使用线性组合代替真实蒸馏/KL 约束。
3. **差分隐私预算校验**：`LeafVerifier::verify_dp` 已支持可选 `clipping_trace` / `accountant_trace` 一致性检查（步级累积与 witness 预算绑定），但电路内仍以噪声关系与预算骨架约束为主。
4. **递归聚合扩展**：
   - 当前聚合电路为 `left + right` 简化版，未验证内层证明的有效性（需要结合 `ProofRecord` 中更丰富的数据或真正嵌入证明验证电路）。
   - 没有区分不同类型证明的公共输入语义，未来可在节点中携带类型标识并加以约束。
5. **动态 k / Trusted Setup**：
   - CLI 和 `zk_run.sh` 已支持传入 `--k`，但未根据向量规模自动估算；某些大型电路仍需手动调大 `k`。
6. **错误处理与一致性**：一些 CLI 调用（例如 `verify_proofs`）仍以哈希占位验证为主，尚未返回严格的“失败即报错”。

## 7. 推荐的后续方向

1. **扩展推理/互学习/DP 电路**：用真实的模型计算和统计约束替换当前占位逻辑。
2. **动态行数估计**：在 `train`、`inference` 等命令中根据 witness 长度自动推断合适的 `k` 并驱动 trusted setup。
3. **统一证明格式**：定义 `.proof` JSON 的 schema（包括 `proof_hex`、`public_inputs_hex`、`params_k`、`vk_hash_hex`、`type` 等），便于外部验证器解析。目前 CLI 会将 Halo2 `params_k` 与 `VerifyingKey` 的 `vk_hash_hex` 一并写入，聚合器可据此拒绝混合不同电路的证明。
   - **Transcript**：当前 Halo2 证明的编码/验证 transcript 由环境变量 `PROXYZK_PROOF_TRANSCRIPT` 决定（`blake2b` 默认；`poseidon` / `keccak` 需要分别启用编译 feature `poseidon_transcript` / `keccak_transcript`）。证明产物与 staged manifest 会写入 `transcript` 字段，verify 侧会强校验 transcript 匹配，避免“用错 transcript 还以为是电路错”。
   - **脚本映射**：`model/zk_run.sh` 会在用户未显式设置 `PROXYZK_PROOF_TRANSCRIPT` 时，基于 `PROOF_SYSTEM` 自动注入（`*poseidon*`/`kzg-in-circuit*`→`poseidon`；`*keccak*`→`keccak`；否则保持默认 `blake2b`）。
4. **递归聚合增强**：在电路中真正验证叶子证明（例如嵌入 `ProofRecord` 的哈希，对应类型约束）。已对 `training_enhanced` / `inference_enhanced` / `mutual_enhanced` / `dp_enhanced`（占位）等类型开启真实验证，`LeafVerifier` 会读取 `.proof` 中 `source` 字段列出的 witness/LUT；`examples/mutual_enhanced/` 提供了最小化示例（详见 `docs/MUTUAL_ENHANCED.md`）。
5. **自动测试**：为每类证明提供最小化示例，验证 CLI + `MockProver` 在多种参数下都能通过。

---

## 8. 深入设计规划（草案）

为后续「真实约束」实现提供参考，便于团队在编码前统一约定。

### 8.1 训练电路（前向 + 损失 + 梯度）

| 模块 | 说明 | 依赖的查表/辅助 |
| --- | --- | --- |
| 数据定点化 | 将 `trainer.py` 导出的浮点张量量化至有限域，例如乘以固定比例 `S` 后取整。 | 需新增 `quantization.rs` 辅助模块，同时在 `trainer.py` 中输出量化尺度。 |
| 线性层 (FC/Conv) | 证明 `y = Wx + b`；可按卷积或矩阵乘实现。 | 不需要查表，但要有矩阵排列规范。 |
| 非线性层 | 主要是 ReLU、Sigmoid、Tanh；卷积模型还包括 MaxPool。 | 通过 lookup table：记录输入→输出映射；或使用 piecewise 多项式。ReLU 查表模块已在 `utils::lookup::ReluTable` 实现，可直接复用。 |
| Softmax / CrossEntropy | `softmax(z)_i = exp(z_i) / Σ exp(z_j)`；`CE = -Σ y_i log p_i`。 | `exp`、`log` 可离散化到查表；需评估精度范围。 |
| 损失反向传播 | 逐层计算梯度；初期可先证明 `grad` 与链式法则一致的局部约束。 | 可能需要更多查表（例如导数函数）。 |
| 梯度累积与更新 | 证明 `grad_total = Σ grad_batch`，以及 `w_new = w_old - lr * grad_total`。 | 已有逻辑，可与前向/损失电路整合。 |

**分块策略**：

- 对每层按「通道/神经元」分批处理，避免单个 region 过长。
- 现有 `PACK=4` 布局可继续沿用：对 FC/Conv 层将激活值按块打包；对卷积可使用行拆分（im2col 输入）。
- 多批样本时，可每个样本实例化一个子电路，再由递归聚合组合。

**前向传播草图（单样本、两层 MLP 示例）**：

```
input (公有/私有: 私有) --> Quantize --> Layer1: FC --> ReLU (lookup) --> Layer2: FC --> logits (公有)
                                                                          \
                                                                           -> Softmax (lookup) --> loss
```

- `input`：来自 `trainer.py` 的量化特征；作为私有 witness（必要时可哈希对外公示）。
- `Layer1/Layer2`：线性层电路验证矩阵乘 + bias；输出作为下一层输入。
- `ReLU`：查询 `ReluTable`，确保输出与查表一致。
- `Softmax`：后续计划使用 `exp/log` 查表（尚未实现），当前设计中作为 TODO。
- `logits` 和 `loss` 可作为公共输出，用于验证模型行为。

### 8.2 推理电路

| 要素 | 目标 | 实施要点 |
| --- | --- | --- |
| ONNX 网络解析 | 只支持白名单算子（线性层、Conv、激活等）。 | 需编写转换工具，将 ONNX graph 映射至 Halo2 子电路组合。 |
| 非线性 | ReLU、GELU 等，与训练电路复用查找表。 | 统一查表生成逻辑。 |
| 输出验证 | 证明电路输出与 `trainer.py` 实际推理结果一致。 | 公共输入包含 logits 哈希或完整向量。 |

### 8.3 互学习电路

| 要素 | 目标 | 实施要点 |
| --- | --- | --- |
| KL 散度 | 验证 `KL(teacher || student)` 的计算正确。 | 依赖 softmax/log 查表。 |
| 噪声 / 蒸馏约束 | 证明添加噪声后的 logits 仍符合指定变换。 | 需要对噪声范围建立查表/约束。 |
| 交互验证 | 证明教师与学生模型之间的知识迁移过程。 | 可与训练电路共享部分模块。 |

### 8.4 差分隐私电路

| 要素 | 目标 | 实施要点 |
| --- | --- | --- |
| 噪声分布 | 验证噪声 samples 来自特定分布（例如拉普拉斯）。 | 查表可以存储 CDF→样本映射；或通过随机种子 + PRF 证明。 |
| 隐私预算 (ε, δ) | 计算并验证消耗的预算值。 | 需要数学公式转为有限域表示，可能通过固定精度查表。 |
| 广义 DP 约束 | 证明梯度裁剪 + 噪声加法满足 DP 机制。 | 结合梯度电路，验证裁剪步骤。 |

### 8.5 递归聚合

- **叶子证明验证**：引入 `verify_leaf` 电路，接受 `ProofRecord` 中的哈希/承诺，确认其来自指定电路。
- **类型标识**：在叶子值中编码类型 ID，聚合时也约束类型兼容。
- **多层聚合**：沿用当前加法电路，但可加入 `lookup` 验证（例如引用事先登记的叶子 Merkle 根）。

### 8.6 基础设施

1. **量化模块** (`src/utils/quantization.rs` + `trainer.py` 对应工具)：统一浮点→有限域转换。
2. **查找表构造** (`src/utils/lookup.rs`)：负责生成/加载 ReLU、exp、log 等查表。当前已实现 ReLU 查表模块，可在后续扩展更多非线性。
3. **电路组合宏**：方便按算子堆叠电路，减少样板代码。
4. **测试框架**：在 `tests/` 目录下加入电路单元测试，覆盖小规模前向/损失/梯度流程。
5. **Witness/量化文档**：详见 `docs/WITNESS_AND_QUANTIZATION.md`，定义了定点策略与文件格式（第一个里程碑已完成文档）。
6. **参数缓存**：`proxyzk setup -k <K> -o params/trusted_setup.bin` 会生成 Halo2 Params 的二进制文件（受限于 K，只需生成一次即可缓存复用）。所有 `.proof` 记录都会携带 `params_k`，无需额外附带 SRS 元数据。

### 8.7 实施里程碑建议

1. **MVP（最小可行）**
   - 选定简单模型（如单层 MLP）实现前向 + 损失电路；
   - 打通量化 → 电路 → MockProver → `.proof` 的完整流程；
   - 编写集成测试，验证单样本/小 batch。

2. **扩展阶段**
   - 支持多层网络、卷积算子；
   - 引入互学习、DP 的真实约束；
   - 完善聚合与验证链路。

3. **优化阶段**
   - 动态 k & trusted setup 自动估算；
   - Lookup 表压缩与缓存；
   - 完整 CI / 自动化测试。

此设计文档需在实施过程中持续更新（记录数据格式、查表精度、约束证明等细节），以确保团队协作时信息同步。

---

如有需要，可在 `docs/` 目录下扩展更多细节，例如各 JSON 字段定义、示例命令等。
- **线性层初始实现**：`ml_ops::linear::LinearCircuit` 已提供 PACK=4 的矩阵乘 + 偏置约束，并在 `tests/linear_tests.rs` 中通过 MockProver 覆盖小规模样例。后续可基于此扩展到更大维度或多层组合。
