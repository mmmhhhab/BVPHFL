# Stage 哈希链设计草案

本设计目标是在现有阶段式推理/递归证明流程中引入可验证的哈希链，以便：

1. **阶段 I/O 可验证**：每个 Halo2 stage 仅向外暴露 `H_in` 与 `H_out` 两个承诺，Nova/聚合器即可在折叠时检查链路完整性；
2. **层级一致性**：层与层之间不再通过复制 `AssignedCell` 建立约束，而是通过 Poseidon 承诺（或其它哈希）证明 witness 中的输入/输出确实一致；
3. **跨语言协作**：Python 端 witness 生成器、Rust 端 StageWitness/StageContext、Nova 驱动遵循统一的 Stage I/O API，在不同阶段逐步落地。

> 下文所有日期以 2025-12-10 为基准，尚未实现的部分会以 TODO 标记。

## 1. Stage I/O API

### 1.1 基础类型

| 名称 | 说明 |
| --- | --- |
| `HashFunction` | 目前支持 `PoseidonBn254`（默认 rate=2 capacity=1），预留 `Keccak256`、`Groth16Native`。 |
| `HashDigest` | 枚举，分别持有 `Poseidon(Vec<Fp>)` 与 `Bytes(Vec<u8>)` 两类表示，便于未来混合哈希。 |
| `LayerHashRecord` | 记录单层的输入/输出/元数据哈希：`{ layer: String, input: Option<HashDigest>, output: Option<HashDigest>, meta: Option<HashDigest> }`。 |
| `StageHashIo` | 阶段级接口：`{ stage_index, hash_fn, chain_in, chain_out, layers: Vec<LayerHashRecord> }`，并提供 `record_layer_digest`、`set_chain_boundary` 等方法。 |

### 1.2 哈希粒度

- **默认**：按层（Layer-level），每层 witness 输出 `H_layer_out = Poseidon(outputs || layer_meta)`；若同层有多分支，可增加子块 `LayerHashRecord::meta` 标记。
- **可选**：按 block / substage，`LayerHashRecord` 的 `layer` 字段允许使用 `block::<name>::<idx>` 命名，以共享统一 API。
- **哈希函数**：短期仅实现 Poseidon（与 Halo2/BN254 原生字段兼容），在 `HashFunction` 上封装参数，确保迁移至 Keccak/Groth16 时无需改动 StageWitness。

### 1.3 Nova 折叠所需公开数据

- `StageHashIo.chain_in`/`chain_out`：Stage `i` 的 `chain_out` 必须等于 Stage `i+1` 的 `chain_in`；
- `StageHashIo.layers[*].output`：可选公开以支持审计；
- 模型级全局承诺 `H_chain = Poseidon(H_out^{(last)} || epoch_meta)` 作为最终公共输入（待 Nova 对接时落地）。

## 2. Witness/Python 调整

1. **Witness JSON schema**：新增 `"hash_chain"` 字段（可选），包含 `stage` 与逐层哈希；若 Python 暂不提供，将由 Rust 端在加载后计算并写回（CLI `--write-stage-hash` 计划中）。
2. **StageSpec 互锁**：`StageSpec` 与 `StageWitness::chunk` 额外记录阶段输入/输出层索引，Rust 端在 `StageSpec::chunk(i)` -> `StageWitness::build_stage_witness` 时填充 `StageHashIo.stage_index = chunk.stage_index`。
3. **StageWitness 扩展**：
   - 新增字段 `pub hash_chain: StageHashIo`；
   - 提供 `stage_hash_io()` 访问器，方便 CLI 将 `(H_in, H_out)` 写入 proof metadata；
   - `refresh_stage_io_from_layers()` 除了同步 `model_input/model_output` 外，也会将空的 `LayerHashRecord` 预先注册，保证后续电路/哈希器可以 in-place 更新。

## 3. StageContext 改造

### 3.1 责任拆分

| 组件 | 旧行为 | 新行为 |
| --- | --- | --- |
| `StageContext` | `outputs_map: HashMap<String, Vec<AssignedCell>>` 负责跨层复制 | 仅维护 `hash_ledger: StageHashIo` + `hash_slots`，所有算子直接把 Poseidon 哈希写入哈希槽并由 ledger 记录。 |
| `StageDependencyTracker` | 仅根据 `outputs_map` 释放层 | 仍保留，但释放逻辑改为依据哈希槽的引用计数/消费者数量，必要时配合 `pin_layer`/`unpin_layer` 管理生命周期。 |

### 3.2 新增 API

- `StageContext::hash_chain()` / `hash_chain_mut()`：返回阶段级 `StageHashIo`；
- `StageContext::record_layer_hash(layer, LayerHashRecord)`：将哈希写入 ledger 并覆盖既有记录；
- `StageContext::set_stage_boundary(H_in/H_out)`：更新阶段链口，并在 drop 时确保二者都已设定；
- `StageContext::take_hash_ledger()`：供 CLI / Nova driver 在证明完成后导出 `(H_in, H_out, layer digests)`。

## 4. 数据流（先行落地部分）

1. **Python**（可选）：按层计算 Poseidon 哈希 → 写入 Witness JSON。
2. **Rust StageWitness**：加载 JSON → 若缺失哈希则创建空 `StageHashIo`；若提供则直接转存。
3. **Halo2 StageContext**：
   - `model_input` 区域将 `Poseidon(model_input)` 写入 `hash_chain.chain_in`；
   - 每个 layer region 完成算子约束后调用 `StageContext::record_layer_hash`；
   - 最后在公共输出绑定阶段将 `hash_chain.chain_out` 设为 `model_output` Poseidon。
4. **输出**：`proxyzk run_stage` / `run_stage_inference` 在写 `.stage_hash.json` 时使用 `StageHashIo` 而非零散字段。
5. **训练 / 互学习**：增强训练电路与互学习 KL 电路现已复用 `StageContext` 的 Poseidon 哈希槽，CLI 在单阶段证明完成后同样输出 `stage_hash_records/` 快照，便于与推理阶段及 Nova 折叠链路交叉验证。

## 5. Implementation TODO（与本次提交相关）

- [x] 新建 `utils::hash_chain` 模块，定义 `HashFunction`、`HashDigest`、`LayerHashRecord`、`StageHashIo`；
- [x] `StageWitness` 新增 `hash_chain` 字段及辅助方法；
- [x] `StageContext` 引入 `hash_ledger`，并暴露读写 API；
- [x] 计算真实 Poseidon 哈希并写入 `StageHashIo`（线性/Conv/ReLU/Softmax/Pooling 等核心算子已接入，其它算子逐步迁移中）；
- [x] Nova driver / CLI 读取 `StageHashIo` 并约束 `(H_in, H_out)`，同时回读 `.stage_hash.json` 做链路校验。
- [x] Constant / Passthrough / Concat / Elementwise 等结构化算子接入 Poseidon 输入校验，`LayerHashRecord::input` 会按照以下约定写入：常量层以自身输出摘要作为输入承诺，Passthrough 继承上游 hash、Concat 将各来源逐一校验并拼接、Elementwise 将左右操作数 witness 拼为单一输入摘要。
- [x] CLI 写入的 `stage{idx}_hash.json` 现包含 `stage_name/client/round/patch` 等上下文，Nova driver 直接消费该文件序列，StageSpec 链路仅作兼容性提示。

## 6. 渐进式落地路径

1. **阶段 0（当前 PR）**：确定 API + 数据结构；StageWitness/StageContext 已能携带哈希占位；
2. **阶段 1**：在 Halo2 层实现 Poseidon gadget，真实填充 `LayerHashRecord` + `StageHashIo`；
3. **阶段 2**：Python witness 写入/校验 hash；StageSpec 仅负责阶段切分，不再强制校验链口（链路一致性完全依赖 `.stage_hash.json`）；
4. **阶段 3**：Nova 递归折叠读取 `(H_in,H_out)` 并作为公共输入；
5. **阶段 4**：StageContext 已删除 `legacy_outputs`，完全依赖哈希槽与哈希链确保层次一致性。

本设计文件会在上述阶段推进后同步更新最新状态。

## 7. StageSpec 与 StageHash JSON 的协同

- StageSpec 仅负责阶段切分；CLI 完全依赖 `.stage_hash.json` 中的 `StageHashIo`：生成阶段证明 → 写入阶段 hash → 立刻回读并验证 `H_out(stage_i) == H_in(stage_{i+1})`，若发现不一致立即报错。
- Python witness 生成器提供 `--verify-stage-hash <dir>` 选项（`stage_spec_utils::verify_stage_hash_chain`），可在需要时对 Rust 产出的 `.stage_hash.json` 进行交叉校验，确保 StageSpec 切分与哈希链口匹配。
- `stage_hash manifest` 不再携带任何 `chain_links`，所有链路一致性检查均依赖 `.stage_hash.json` / `StageHashIo` 提供的信息。
- StageSpec `version=2` 起新增 `layer_name`、`tile`、`tile_plan` 字段：Python witness 在对 Conv 层自动切片时会为每个 tile 生成独立 chunk，Rust CLI 解析后会将 `StageChunk.tile` 写入 StageContext/StageHashIo，并在阶段证明/`stage_hash.json` 中回填 `tile` 元数据，Nova driver 亦以该信息作为 per-tile 断言依据。

### 7.1 `.stage_hash.json` 现为唯一真源

- CLI 在生成每个阶段证明后，使用 `StageHashIo` 写出 `stage{idx}_hash.json`，包含 `stage_name/client/round/patch_range/witness_name`、链口哈希以及对应证明/公共输入路径。Nova driver 发现阶段目录后会优先消费这些快照文件（若缺失则报错），不再依赖 StageSpec 推断链路。
- `.stage_hash.json` 中的 `hash_chain.chain_in/chain_out` 即 Stage `H_in/H_out`，`layer_range` 仅用于调试。旧版 `manifest.json` 仍会生成，但仅起索引作用。链路一致性由 CLI 与 Nova driver 双侧基于 `.stage_hash.json` 自动验证。
- 文档/StageSpec 说明中新增了 Constant/Passthrough/Concat/Elementwise 的 `input_digest` 语义：Constant 记为自身输出哈希（便于将常量 Tensor 视作 stage 输入），Passthrough 直接继承来源哈希且追加 Poseidon 约束，Concat/Elementwise 则分别对所有来源层执行输入哈希校验后，将 witness 输入拼接为 `LayerHashRecord::input`，确保链路与 StageSpec 描述保持一致。

### 7.2 CLI / Nova 使用示例

- **按 tile 推理阶段**：开启 Conv 切片与阶段强制 per-layer 时，可直接通过环境变量控制：

  ```bash
  PROXYZK_CONV_TILE_H=32 \
  PROXYZK_CONV_TILE_W=32 \
  PROXYZK_TILE_LAYERS=conv1,conv2 \
  INFERENCE_FORCE_EACH_LAYER=true \
  PROOF_SYSTEM=nova-halo2 \
  bash zk_run.sh ACTION=prove PROOF_TYPE=inference CLIENT=0 ROUND=0
  ```

  推理 CLI 会在 `proofs/…/stage_hash_records/` 下生成 `stage00_hash.json`、`stage01_hash.json`……每个文件都带有 `tile` 元数据（`row_range/col_range/tile_index`），阶段日志中也会显示 `scope_token=rXXX_cYYY`，便于比对 StageSpec。若检测到 `H_out(stage_i) != H_in(stage_{i+1})`，CLI 会立即报错并给出 tile 标签。

- **Nova driver**：`nova_driver.rs` 读取阶段目录时会优先寻找 `.stage_hash.json`，按 `stage_index` 排序校验链路，再将 `StageHashIo` 注入递归电路的公共输入。StageSpec 现在只决定“有哪些 stage/tile 需要证明”，链路本身完全依赖 `.stage_hash.json`。若目录中遗失某个 tile 的 hash 文件，Nova driver 会拒绝继续递归。

- **互学习流水线**：`proxyzk mutual --force-enhanced` 同样会在输出目录下写入单阶段的 `stage_hash.json`（`stage_name = mutual::basic` 或 `mutual_learning::student_logits`）。聚合器可直接读取 `hash_chain.chain_in/out` 并确保与推理阶段一致，必要时可将 `--stage-hash-dir` 指向该目录以做额外校验。

- **Python cross-check**：`stage_spec_utils.py verify-stage-hash --dir stage_hash_records/` 可将 Rust 输出与 Python 预期链口对比。当 `StageSpec` 仍用于辅助生成 patch/tile 时，可在该脚本的输出中看到 `deprecated: chain_links` 提示，表示链路验证已迁移到 `.stage_hash.json`。
