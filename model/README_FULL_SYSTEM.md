# ProxyZK 全系统说明（更新版）

本仓库当前支持训练/推理/互学习/DP 四类证明，以及两种聚合路径：

- 常规聚合（pipeline 聚合）
- `--full-recursive` 递归 SNARK 聚合（父电路内验证子证明）

---

## 1. 构建

```bash
cargo build --release
```

若要使用 full-recursive 与递归 benchmark：

```bash
cargo build --release --features recursive_snark
```

---

## 2. 核心能力

### 2.1 训练证明（training_enhanced）

- 更新约束：`w_new = w_old - lr * grad`
- 前向/反向绑定：线性层、ReLU、softmax/MSE、梯度布局
- 优化器语义：`sgd / momentum / adam`
- DP-SGD 语义链：clipping、noise、epsilon/delta accountant（已接入主训练证明）

### 2.2 推理/互学习/DP

- `inference_basic / inference_enhanced(_stage)`
- `mutual_basic / mutual_enhanced`
- `dp`（独立 DP 电路）

### 2.3 Full-recursive 聚合

`aggregate --full-recursive` 会做真实递归验证（不是仅 hash-tree 管理）。

支持 leaf 类型：

- `inference_basic`
- `training_enhanced`
- `inference_enhanced_stage` / `inference_enhanced`
- `mutual_basic` / `mutual_enhanced`
- `dp`

> full-recursive 模式要求 leaf transcript=`poseidon`。

### 2.4 聚合策略与审计

`aggregate-policy` 提供：

- verified set 空/过小处理
- staleness/freshness 检查
- rejection reason（含 `future_round` / `future_timestamp`）
- 审计日志（`decision_reason` + `policy` 快照）

---

## 3. 常用命令

### 3.1 可信设置

```bash
proxyzk setup --k 17 --output params/trusted_setup.bin
```

### 3.2 训练证明

```bash
proxyzk train \
  --params params/trusted_setup.bin \
  --weights-old proof/round_0_client_0_weights_old.json \
  --gradients proof/round_0_client_0_gradients.json \
  --weights-new proof/round_0_client_0_weights_new.json \
  --training-witness proof/round_0_client_0_training_witness.json \
  --lookup-meta proof/round_0_client_0_relu_table.json \
  --output proofs/training_client0_round0.proof
```

### 3.3 Full-recursive 聚合

```bash
proxyzk aggregate \
  --params params/trusted_setup.bin \
  --proof proofs/training_client0_round0.proof \
  --proof proofs/training_client1_round0.proof \
  --output proofs/recursive/full_recursive_artifact.json \
  --k 18 \
  --full-recursive
```

### 3.4 聚合策略审计

```bash
proxyzk aggregate-policy \
  --input proofs/candidates.json \
  --output proofs/aggregation_audit.json \
  --current-round 12 \
  --min-verified-set 2 \
  --max-staleness-rounds 2 \
  --max-age-secs 21600
```

### 3.5 递归 benchmark

```bash
cargo run --features recursive_snark --bin recursive_bench -- \
  --params params/trusted_setup.bin \
  --artifact proofs/recursive/artifact.json \
  --benchmark-output proofs/recursive/bench.json \
  --proof proofs/a.proof --proof proofs/b.proof
```

---

## 4. 测试建议

- 聚合策略单测：`cargo test --lib pipeline::aggregation_strategy::tests::`
- 训练 optimizer/DP 约束单测：`cargo test --lib optimizer_dp_constraints`
- full-recursive 非 poseidon 拒绝：`cargo test --features recursive_snark full_recursive_rejects_non_poseidon_leaf`

---

## 5. 参考文档

- `docs/FULL_PIPELINE_GUIDE.md`
- `docs/WITNESS_SCHEMA.md`
- `docs/SYSTEM_STATUS.md`
