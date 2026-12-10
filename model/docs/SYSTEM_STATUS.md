# ProxyZK 系统现状（2026-03）

## 1. 当前能力摘要

- **训练证明（training_enhanced）**
  - 基础更新约束：`w_new = w_old - lr * grad`
  - 前向/反向绑定：线性层、ReLU、softmax/MSE、梯度布局绑定
  - **优化器语义**：`sgd / momentum / adam`
  - **DP-SGD 链接入主训练证明**：clipping、noise、epsilon/delta accountant 关系已进入训练主电路约束（不再只停留在独立 DP 模块）

- **推理证明**
  - `inference_basic` 与 `inference_enhanced(_stage)` 均可运行
  - 支持 staged/tile witness 路径

- **互学习证明**
  - `mutual_basic / mutual_enhanced` 均可运行，增强路径含 KL/log 等约束

- **DP 证明**
  - 独立 `dp` 电路仍保留（噪声、budget、PRF trace 等）
  - 同时训练主证明已可绑定 DP-SGD 关键语义

- **递归聚合**
  - `aggregate --full-recursive` 已支持**电路内验证子证明**（full recursive SNARK）
  - leaf 类型支持：
    - `inference_basic`
    - `training_enhanced`
    - `inference_enhanced_stage` / `inference_enhanced`
    - `mutual_basic` / `mutual_enhanced`
    - `dp`
  - full-recursive 模式要求 leaf transcript=`poseidon`

- **聚合策略（第5部分）**
  - 已实现 verified set 筛选、staleness/freshness 检查、rejection reason、audit log
  - 支持空集/小集合 fallback（keep previous 或 abort）
  - 审计日志包含决策原因与策略快照

---

## 2. 关键命令

### 2.1 Full-recursive 聚合

```bash
proxyzk aggregate \
  --params params/trusted_setup.bin \
  --proof a.proof --proof b.proof \
  --output proofs/recursive_artifact.json \
  --k 18 \
  --full-recursive
```

### 2.2 聚合策略与审计日志

```bash
proxyzk aggregate-policy \
  --input proofs/candidates.json \
  --output proofs/aggregation_audit.json \
  --current-round 12 \
  --min-verified-set 2 \
  --max-staleness-rounds 2 \
  --max-age-secs 21600
```

### 2.3 递归 benchmark

```bash
cargo run --features recursive_snark --bin recursive_bench -- \
  --params params/trusted_setup.bin \
  --artifact proofs/recursive_artifact.json \
  --benchmark-output proofs/recursive_bench.json \
  --proof a.proof --proof b.proof
```

---

## 3. 已补齐的测试/基准方向

- correctness：
  - full-recursive 非 poseidon leaf 拒绝测试
  - replay 验证路径（root snark by replay）
- failure cases：
  - 聚合策略包含 staleness/freshness/duplicate/future-* 拒绝原因
- benchmark：
  - `prove_time_ms`
  - `verify_time_ms`
  - `leaf_replay_time_ms`
  - `tree_replay_time_ms`
  - `root_verify_time_ms`
  - `root_proof_size_bytes`

---

## 4. Python / 链上联邦实验当前约定（2026-05-11 已确认）

- **轮次精度统计位置**
  - `trainer.py` 已改为：每轮 `private/proxy accuracy` 在**聚合完成后**记录。
  - 因此 `round_metrics` / `summary` 里的精度，表示该轮最终聚合模型，而不是聚合前本地模型。

- **MNIST 链路当前推荐参数（30 轮对照）**
  - `private_model=EnhancedZKFriendlyCNN`
  - `proxy_model=cnn1`
  - `optimizer=sgd`
  - `lr=0.01`
  - `batch_size=64`
  - `n_epochs=1`
  - `n_clients=4`
  - `n_client_data=1000`
  - `dml_weight=0.2`
  - `major_percent=0.3`
  - `use_private_SGD=0`

- **直接链式训练（clean / ungated attack）**
  - 入口：`scripts/supplement/run_chain_gated_vs_ungated_accuracy.sh`
  - clean 与 ungated attack 使用 `run_exp.py --comm_backend chain`
  - 关键设置：`CHAIN_REQUIRE_ZK_VERIFY=0`
  - 这一路径用于测**不做证明门控**时的最终精度与轮时延。

- **严格门控训练（gated attack）**
  - 入口：`scripts/supplement/run_chain_gated_vs_ungated_accuracy.sh`
  - 通过 `run_chain_agg_verify.sh` 驱动严格验真链路
  - 当前确认的递归/门控开关：
    - `DELEGATE_VERIFY_PROOF=1`
    - `DELEGATE_REQUIRE_SIGNATURE=1`
    - `DELEGATE_REQUIRE_GRADIENT_HASH=1`
    - `RUST_PROVE_VERIFY_EACH_ROUND=1`
    - `RUST_ROUND_ROOT_ONLY_VERIFY=1`
    - `CHAIN_VERIFY_ROOT_ONCHAIN=1`
    - `CHAIN_REQUIRE_ROOT_ONCHAIN=1`
  - 含义：每轮先生成并验证 leaf proof，再只对**递归 root proof**做链上验证，最后只聚合验证通过客户端。

- **递归与非递归开销对照**
  - `scripts/supplement/run_mnist_schemeb_scale_recursion_suite.sh` 保留一轮递归 root / 非递归 stage-sum 导出与统计。
  - 当前语义：
    - 递归：链上只验 `1` 次 root proof
    - 非递归：链上逐个验证该轮所有 stage proof

- **攻击实验说明**
  - `forged_submission` 现阶段表示：恶意客户端篡改其**上传提交**中的梯度/更新数据。
  - 在 ungated chain 路径中，该篡改提交会进入聚合，因此会显著拉低代理模型精度。
  - 在 gated chain 路径中，该提交应在证明/签名/梯度哈希门控后被拒绝，不参与聚合。
