# ProxyZK 全流程启动指南

本文总结了从编译二进制到生成训练/推理/差分隐私/互学习证明，再到按客户端递归聚合的一套完整操作步骤。默认工作目录为：

```
${REPO_ROOT}/model
```

---

## 1. 编译 ProxyZK 二进制

```bash
cd ${REPO_ROOT}/model

CARGO_TARGET_DIR=$PWD/target_local \
CARGO_TARGET_TMPDIR=$PWD/target_local/tmp \
cargo build --release

export BIN=$PWD/target_local/release/proxyzk
```

---

## 2. 训练证明（示例：client 0~3 × round 0~1）

```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=training PROOF_DIR=$PWD/proof
```

- **输入**：`proof/round_*` 系列 JSON（`weights_old`/`gradients`/`weights_new`/`training_witness`/`relu_table`）
- **输出**：`proofs/training_client{c}_round{r}.proof`
- **日志**：`logs/zk_run_YYYYMMDD_HHMMSS.log`
- **StageSpec**：若 `round_*_training_witness.json` 同目录下存在 `_stage_spec.json`（`trainer.py` 已默认写出），脚本会自动附加 `--stage-spec` 分阶段运行；也可通过 `TRAINING_STAGE_SPEC_*` 环境变量强制重新生成或关闭此功能，用于 32GB 内存场景下的低内存证明。

---

## 3. 推理证明

### 3.1 增强推理（需要 ONNX 模型）

```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=inference PROOF_DIR=$PWD/proof
```

确保 `proof/inference_client*_round*.json` 有对应的 `--model` 文件（脚本会自动从同目录推断，或在运行时通过环境变量/参数传入）。

- 若 witness 含大量卷积，可通过 `python stage_spec_utils.py emit --witness ... --stage-chunk 1 --stage-use-tiles true` 重新生成极细的 StageSpec，再配合 `PROXYZK_STAGE_MAX_OUTPUT`, `PROXYZK_STAGE_TILE_ROW_CHUNK`, `PROXYZK_STAGE_TILE_COL_CHUNK` 等变量把每个阶段压缩到 2^14~2^16 行。此模式下 `zk_run.sh` 会为每个阶段生成独立 `.proof`，最后复制末阶段作为整体输出。
- 需要让不同阶段使用不同的电路规模时，可设置 `INFERENCE_STAGE_K_LIST=14,15,16`（逗号分隔），脚本会对阶段 0/1/2 分别应用对应的 k，从而在每段内复用较小的 SRS。

### 3.2 基础推理（无模型时）

```bash
DISABLE_ENHANCED=true \
bash zk_run.sh ACTION=prove PROOF_TYPE=inference PROOF_DIR=$PWD/proof
```

输出文件位于 `proofs/inference_client*_round*.proof`。

---

## 4. 差分隐私（DP）证明

```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=dp PROOF_DIR=$PWD/proof
```

请确认：

- `dp_client*_round*.json` 中的 `sigma_lookup` 路径与实际文件一致；
- `sigma_lookup_client*_round*.json` 已放在 `PROOF_DIR` 或可被路径解析到的位置。

输出：`proofs/dp_client*_round*.proof`

---

## 5. 互学习（Mutual）证明

### 基础互教

```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=mutual PROOF_DIR=$PWD/proof
```

### 增强互教（带 KL + log 查表）

```bash
FORCE_ENHANCED=true \
bash zk_run.sh ACTION=prove PROOF_TYPE=mutual PROOF_DIR=$PWD/proof
```

需准备 `training_witness` 和可选的 `lookup_meta`，脚本会自动从 witness 路径推断。

输出：`proofs/mutual_client*_round*.proof`

---

## 6. Full-recursive 聚合（推荐）

示例：直接对多份 leaf proof 做**电路内递归验证**聚合。

```bash
cargo run --release --features recursive_snark -- \
  aggregate \
  --params params/trusted_setup.bin \
  --proof proofs/training_client0_round0.proof \
  --proof proofs/training_client1_round0.proof \
  --output proofs/recursive/full_recursive_artifact.json \
  --k 18 \
  --full-recursive
```

注意：

- full-recursive 模式要求 leaf transcript=`poseidon`；
- 当前支持 leaf 类型：`inference_basic / training_enhanced / inference_enhanced_stage / inference_enhanced / mutual_basic / mutual_enhanced / dp`。

---

## 7. 按客户端聚合训练证明（兼容旧流程）

示例：4 个客户端分别聚合，结果写入 `proofs/aggregates/client{cid}/aggregated_proof.json`。

```bash
for cid in 0 1 2 3; do
  ENABLE_AGGREGATION=true \
  AGGREGATION_PATTERN="training_client${cid}_round*.proof" \
  OUTPUT_DIR=$PWD/proofs/aggregates/client${cid} \
  bash zk_run.sh ACTION=aggregate PROOF_DIR=$PWD/proof
done
```

- 如需一次性聚合所有客户端，改回 `AGGREGATION_PATTERN='training_client*_round*.proof'`。
- 聚合时脚本会逐个叶子验证（即使每个客户端的验证密钥不同也可继续）。

---

## 8. 聚合策略筛选与审计日志

当需要对 `verified set` 做轮次/时间/去重治理时，使用：

```bash
cargo run --release -- \
  aggregate-policy \
  --input proofs/candidates.json \
  --output proofs/aggregation_audit.json \
  --current-round 12 \
  --min-verified-set 2 \
  --max-staleness-rounds 2 \
  --max-age-secs 21600 \
  --allow-empty-fallback true \
  --allow-small-fallback true
```

输出审计日志会包含：

- 每条候选的 `accepted/rejected`
- `rejection_reason`（如 `stale_round/expired_by_ttl/duplicate_client/future_round/future_timestamp`）
- `decision_reason`
- 生效策略快照 `policy`

---

## 9. 递归证明 benchmark

```bash
bash scripts/run_recursive_bench.sh \
  params/trusted_setup.bin \
  proofs/recursive/artifact.json \
  proofs/recursive/bench.json \
  proofs/training_client0_round0.proof \
  proofs/training_client1_round0.proof
```

bench 输出包含 `prove_time_ms / verify_time_ms / leaf_replay_time_ms / tree_replay_time_ms / root_verify_time_ms / root_proof_size_bytes`。

---

## 9.1 当前推荐的 MNIST 链式对照脚本

### 调参后的 clean / ungated / gated 30 轮对照

```bash
bash scripts/supplement/run_chain_gated_vs_ungated_accuracy.sh
```

默认参数：

- `private_model=EnhancedZKFriendlyCNN`
- `proxy_model=cnn1`
- `lr=0.01`
- `batch_size=64`
- `n_epochs=1`
- `dml_weight=0.2`
- `major_percent=0.3`
- `n_rounds=30`

其中 gated 路径默认开启：

- `DELEGATE_VERIFY_PROOF=1`
- `DELEGATE_REQUIRE_SIGNATURE=1`
- `DELEGATE_REQUIRE_GRADIENT_HASH=1`
- `RUST_PROVE_VERIFY_EACH_ROUND=1`
- `RUST_ROUND_ROOT_ONLY_VERIFY=1`
- `CHAIN_VERIFY_ROOT_ONCHAIN=1`
- `CHAIN_REQUIRE_ROOT_ONCHAIN=1`

即每轮先验证 leaf proof，再只对递归 root proof 做链上验证，最后只聚合验证通过客户端。

### 客户端可扩展性实验

```bash
bash scripts/supplement/run_chain_scalability_accuracy.sh
```

默认统计 `4 / 16 / 50` 客户端、`30` 轮、无攻击、无验证门控的 clean chain 时延与精度，用于观察客户端数量增长对训练吞吐的影响。

---

## 10. 常用检查命令

### 查看最新日志

```bash
tail -f logs/zk_run_*.log
```

### 检查训练证明的 VK 哈希

```bash
python - <<'PY'
import json, glob
for path in sorted(glob.glob('proofs/training_client*_round*.proof')):
    with open(path) as f:
        data = json.load(f)
    print(path, data['vk_hash_hex'])
PY
```

---

## 11. 环境变量速查

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `BIN` | `target/release/proxyzk` | 可执行文件路径 |
| `PROOF_DIR` | `./proof` | witness/模型输入目录 |
| `OUTPUT_DIR` | `./proofs` | 证明输出目录 |
| `PARAMS_FILE` | `./params/trusted_setup.bin` | 可信设置 |
| `PROOF_TYPE` | `training` | `prove` 时的类型（`training/inference/dp/mutual/all`） |
| `ENABLE_AGGREGATION` | `false` | `prove` 结束后是否自动聚合 |
| `AGGREGATION_PATTERN` | `*.proof` | 聚合匹配模式 |
| `DISABLE_ENHANCED` / `FORCE_ENHANCED` | `false` | 控制各电路是否使用增强版本 |
| `PROXYZK_TRAINING_MIN_K` | `17` | 训练增强电路推荐的最小学位；可调到 `14~16` 以便在参数足够小的模型上减少内存占用 |
| `INFERENCE_STAGE_K_LIST` | 空 | 指定每个推理阶段使用的 `k`（逗号分隔，如 `14,15,16`），配合 StageSpec 把大模型拆成多份小证明 |
| `INFERENCE_STAGE_MAX_K` | 空 | 目标阶段 `k`（如 `15`）。设置后脚本会改用 `stage_spec_utils.py emit` 并根据该 `k` 自动限制单阶段输出行数，避免电路膨胀 |
| `INFERENCE_STAGE_USE_TILES` | `auto` | 生成 StageSpec 时是否强制启用 tile 拆分（`true/false/auto`），配合 `INFERENCE_STAGE_MAX_K` 可把大层切成多块 |
| `INFERENCE_STAGE_FORCE_REBUILD` | `false` | 设为 `true` 时，每次 `zk_run.sh` 都会删除旧的推理 StageSpec 并按当前参数重建，方便调不同的 `k`/chunk |
| `INFERENCE_STAGE_SPEC_BACKEND` | `auto` | `auto/python/binary`，默认自动；当设置为 `python` 时总是使用 `stage_spec_utils.py emit` 生成 StageSpec |
| `TRAINING_STAGE_SPEC_ENABLED` | `true` | 是否自动为训练证明附加 StageSpec（多阶段运行可显著降低内存） |
| `TRAINING_STAGE_SPEC_AUTO_EMIT` | `true` | 若 StageSpec 缺失，是否调用 `stage_spec_utils.py emit --kind training` 自动生成 |
| `TRAINING_STAGE_CHUNK` | 空 | 训练 StageSpec 自动生成时的阶段层数限制（缺省使用脚本内自适应） |
| `TRAINING_STAGE_USE_TILES` | `auto` | 训练 StageSpec 是否启用 tile 切片（`true/false/auto`） |
| `CLIENT_START`, `N_CLIENTS` | `0`, `4` | 批量证明遍历范围 |
| `ROUND_START`, `N_ROUNDS` | `0`, `200` | 批量证明遍历范围 |

利用以上步骤即可完成“训练 → 多种证明 → 递归聚合”的完整流程。如需定制单个客户端/轮次或更改聚合输出路径，可参考 `zk_run.sh` 内各函数的实现进一步调整。
