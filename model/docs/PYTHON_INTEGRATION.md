# 🔗 ProxyZK 与 Python 训练集成指南

本指南详细说明如何将 ProxyZK 证明系统与您的 Python 训练脚本（train.py）集成。

---

## 📋 目录

1. [文件映射关系](#文件映射关系)
2. [快速开始](#快速开始)
3. [详细集成步骤](#详细集成步骤)
4. [证明类型说明](#证明类型说明)
5. [常见问题](#常见问题)

---

## 📁 文件映射关系

### Python训练输出 → ZK证明输入

您的 `train.py` 脚本在每轮训练后会导出以下文件到 `model/proof/` 目录：

| Python输出文件 | 用途 | 对应ZK证明 |
|---------------|------|-----------|
| `model_client{rank}_round{r}.onnx` | 模型结构 | 推理证明 |
| `input_client{rank}_round{r}.json` | 输入数据 | 推理证明 |
| `calibration_client{rank}_round{r}.json` | 校准数据 | 推理证明 |
| `round_{r}_client_{rank}_weights_old.json` | 训练前权重 | **训练证明** ✨ |
| `round_{r}_client_{rank}_gradients.json` | 梯度 | **训练证明** ✨ |
| `round_{r}_client_{rank}_weights_new.json` | 训练后权重 | **训练证明** ✨ |
| `teacher_logits_client{rank}_round{r}.json` | 教师logits | 互学习证明 |
| `noisy_logits_client{rank}_round{r}.json` | 加噪logits | 互学习证明 |
| `dp_noise_client{rank}_round{r}.json` | DP噪声 | 差分隐私证明 |
| `round_{r}_client_{rank}_message.json` | MPI消息 | 通信证明 |

### 文件内容格式

#### 1. 梯度文件 (gradients.json)
```json
{
  "gradients": [0.001, -0.002, 0.003, ...],
  "learning_rate": 0.001,
  "optimizer": "sgd"
}
```

#### 2. 权重文件 (weights_old.json / weights_new.json)
```json
{
  "weights": [0.5, 0.3, -0.2, 0.8, ...]
}
```

#### 3. MPI消息记录 (message.json)
```json
{
  "from_rank": 0,
  "to_rank": 1,
  "round": 0,
  "data_hash": "sha256:abc123...",
  "timestamp_send": 1699012345.678,
  "message_type": "weight_exchange"
}
```

---

## 🚀 快速开始

### 方法1: 使用Shell脚本（推荐）

```bash
# 1. 运行Python训练（生成证明输入）
mpirun -n 4 python train.py --algorithm ProxyFL --n_rounds 2

# 2. 生成所有证明
bash zk_run.sh ACTION=prove PROOF_TYPE=all N_CLIENTS=4 N_ROUNDS=2

# 3. 验证证明
bash zk_run.sh ACTION=verify
```

### 方法2: 使用Python集成

```python
from examples.python_integration import ProxyZKIntegration

# 初始化
zk = ProxyZKIntegration(
    proof_dir="model/proof",
    output_dir="proofs"
)

# 生成证明
zk.generate_proof(
    proof_type="training",
    n_clients=4,
    n_rounds=2
)

# 验证
zk.verify_proofs()
```

---

## 📚 详细集成步骤

### Step 1: 运行训练并生成证明输入

您的 `train.py` 已经包含了完整的证明文件导出功能：

```python
# train.py 中的关键代码（已有）

def export_proof_artifacts(client, round_idx, ...):
    """导出ZK证明所需的所有文件"""
    
    # ✅ 1. 导出ONNX模型
    torch.onnx.export(client.proxy_model, ...)
    
    # ✅ 2. 导出梯度
    if hasattr(client, 'last_gradients'):
        grad_dict = {
            'gradients': client.last_gradients.cpu().numpy().flatten().tolist(),
            'learning_rate': float(...),
            'optimizer': 'sgd',
        }
        with open(grad_path, 'w') as f:
            json.dump(grad_dict, f)
    
    # ✅ 3. 导出训练前后权重
    # weights_old, weights_new
    
    # ✅ 4. 导出MPI消息记录
    # message.json
```

**运行训练**:
```bash
# 单机多进程
mpirun -n 4 python train.py \
    --algorithm ProxyFL \
    --dataset cifar10 \
    --n_rounds 2 \
    --n_epochs 1 \
    --batch_size 32

# 训练完成后，检查输出
ls model/proof/
```

### Step 2: 检查生成的文件

```bash
# 使用提供的脚本检查
bash zk_run.sh ACTION=list PROOF_DIR=model/proof

# 或手动检查
tree model/proof/
```

**期望输出**:
```
model/proof/
├── model_client0_round0.onnx
├── input_client0_round0.json
├── round_0_client_0_gradients.json
├── round_0_client_0_weights_old.json
├── round_0_client_0_weights_new.json
├── round_0_client_0_message.json
├── ... (更多客户端和轮次)
```

### Step 3: 生成ZK证明

#### 选项A: 生成特定类型证明

```bash
# 只生成训练证明
bash zk_run.sh ACTION=prove PROOF_TYPE=training N_CLIENTS=4 N_ROUNDS=2

# 只生成DP证明
bash zk_run.sh ACTION=prove PROOF_TYPE=dp N_CLIENTS=4 N_ROUNDS=2

# 只生成推理证明
bash zk_run.sh ACTION=prove PROOF_TYPE=inference N_CLIENTS=4 N_ROUNDS=2

# 只生成互学习证明
bash zk_run.sh ACTION=prove PROOF_TYPE=mutual N_CLIENTS=4 N_ROUNDS=2
```

#### 选项B: 生成所有证明

```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=all N_CLIENTS=4 N_ROUNDS=2
```

#### 选项C: 使用Python接口

```python
from examples.python_integration import ProxyZKIntegration

zk = ProxyZKIntegration()

# 检查文件状态
status = zk.check_training_outputs(client=0, round_idx=0)
print("文件状态:", status)

# 生成训练证明
zk.generate_proof(proof_type="training", n_clients=4, n_rounds=2)

# 生成所有类型
zk.generate_proof(proof_type="all", n_clients=4, n_rounds=2)
```

### Step 4: 验证证明

```bash
# 使用脚本验证
bash zk_run.sh ACTION=verify OUTPUT_DIR=proofs

# 或使用Python
python -c "
from examples.python_integration import ProxyZKIntegration
zk = ProxyZKIntegration()
zk.verify_proofs()
"
```

### Step 5: 查看结果

```bash
# 查看生成的证明
ls proofs/

# 查看证明摘要
python examples/python_integration.py
```

**输出示例**:
```
proofs/
├── training_client0_round0.proof
├── training_client1_round0.proof
├── dp_client0_round0.proof
├── inference_client0_round0.proof
├── mutual_client0_round0.proof
└── ...
```

---

## 🎯 证明类型说明

### 1. 训练证明 (Training Proof)

**证明内容**: 客户端正确执行训练更新（支持 `sgd / momentum / adam`），并可绑定 DP-SGD 语义

**需要的文件**:
- `weights_old.json` - 更新前的权重
- `gradients.json` - 计算的梯度
- `weights_new.json` - 更新后的权重
- `training_witness.json` - 前向/反向/round_trace（可选包含 optimizer + DP step trace）

**验证约束**:
```
weights_new = weights_old - learning_rate × gradients
```

若 `gradients.json` 指定 `optimizer=momentum/adam` 或 `use_private_sgd=true`，训练增强电路会额外验证：

- optimizer state 迁移（momentum/variance）
- clipping / noise 关系
- epsilon / delta accountant 累积关系

**生成命令**:
```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=training N_CLIENTS=4 N_ROUNDS=2
```

### 2. 差分隐私证明 (DP Proof)

**证明内容**: DP噪声与隐私预算关系满足约束（独立 DP 证明）

**需要的文件**:
- `dp_noise.json` - 添加的噪声

**验证约束**:
- 噪声分布符合 Laplace(0, sensitivity/ε)
- 隐私预算 ε 符合要求

**生成命令**:
```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=dp N_CLIENTS=4 N_ROUNDS=2
```

### 3. 推理证明 (Inference Proof)

**证明内容**: 模型推理计算正确

**需要的文件**:
- `model_client*.onnx` - ONNX模型
- `input_client*.json` - 输入数据
- `calibration_client*.json` - 校准数据

**验证约束**:
- output = model(input)
- 计算过程正确

**生成命令**:
```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=inference N_CLIENTS=4 N_ROUNDS=2
```

### 4. 互学习证明 (Mutual Learning Proof)

**证明内容**: 知识蒸馏过程正确

**需要的文件**:
- `teacher_logits.json` - 教师模型输出
- `noisy_logits.json` - 加噪后的学生输出

**验证约束**:
- KL散度计算正确
- 噪声添加正确

**生成命令**:
```bash
bash zk_run.sh ACTION=prove PROOF_TYPE=mutual N_CLIENTS=4 N_ROUNDS=2
```

---

## 🔄 完整工作流示例

### 训练 + 证明生成 + 验证

```bash
#!/bin/bash
# complete_workflow.sh

set -e

echo "🚀 开始完整工作流..."

# 1. 训练
echo "📍 Step 1: 运行训练"
mpirun -n 4 python train.py \
    --algorithm ProxyFL \
    --dataset cifar10 \
    --n_rounds 2 \
    --n_epochs 1 \
    --batch_size 32

# 2. 检查文件
echo "📍 Step 2: 检查生成的文件"
bash zk_run.sh ACTION=list

# 3. 生成所有证明
echo "📍 Step 3: 生成ZK证明"
bash zk_run.sh ACTION=prove PROOF_TYPE=all N_CLIENTS=4 N_ROUNDS=2

# 4. 验证证明
echo "📍 Step 4: 验证证明"
bash zk_run.sh ACTION=verify

echo "✅ 完整工作流完成!"
```

运行:
```bash
chmod +x complete_workflow.sh
./complete_workflow.sh
```

---

## 💡 高级用法

### 1. 在训练循环中实时生成证明

修改 `train.py` 中的训练循环：

```python
def train_proxy_push(client, eval_data, comm, logger, args):
    # ... 原有代码 ...
    
    # ✅ 添加：初始化ZK集成
    from examples.python_integration import ProxyZKIntegration
    zk = ProxyZKIntegration()
    
    for round_idx in range(n_rounds):
        # 训练
        dml_training_loop(client, logger, args)
        
        # 导出证明文件
        export_proof_artifacts(...)
        
        # ✅ 立即生成当前轮次的证明
        if comm.Get_rank() == 0:  # 只在rank 0执行
            zk.generate_proof(
                proof_type="training",
                n_clients=args.n_clients,
                n_rounds=round_idx + 1  # 只生成到当前轮
            )
        
        # MPI 同步...
```

### 2. 自定义证明生成逻辑

```python
from examples.python_integration import ProxyZKIntegration

class CustomZKIntegration(ProxyZKIntegration):
    """自定义的ZK集成类"""
    
    def generate_proof_with_retry(self, proof_type, max_retries=3):
        """带重试的证明生成"""
        for attempt in range(max_retries):
            try:
                success = self.generate_proof(proof_type)
                if success:
                    return True
                print(f"尝试 {attempt + 1} 失败，重试...")
            except Exception as e:
                print(f"错误: {e}")
        return False
    
    def generate_proof_parallel(self, proof_types):
        """并行生成多种类型证明"""
        from concurrent.futures import ThreadPoolExecutor
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(self.generate_proof, pt): pt 
                for pt in proof_types
            }
            results = {}
            for future in futures:
                pt = futures[future]
                try:
                    results[pt] = future.result()
                except Exception as e:
                    print(f"{pt} 失败: {e}")
                    results[pt] = False
        return results

# 使用
zk = CustomZKIntegration()
results = zk.generate_proof_parallel(["training", "dp", "inference"])
print("证明生成结果:", results)
```

### 3. 监控证明生成进度

```python
def monitor_proof_generation(zk_integration, n_clients, n_rounds):
    """监控证明生成进度"""
    import time
    
    total_expected = n_clients * n_rounds * 4  # 4种证明类型
    
    print(f"预期生成 {total_expected} 个证明...")
    
    start_time = time.time()
    
    # 生成证明
    zk_integration.generate_proof(proof_type="all", n_clients=n_clients, n_rounds=n_rounds)
    
    # 检查结果
    summary = zk_integration.get_proof_summary()
    elapsed = time.time() - start_time
    
    print(f"\n证明生成完成:")
    print(f"  总计: {summary['total']}/{total_expected}")
    print(f"  耗时: {elapsed:.2f}秒")
    print(f"  平均: {elapsed/max(1, summary['total']):.2f}秒/证明")
    
    return summary

# 使用
zk = ProxyZKIntegration()
summary = monitor_proof_generation(zk, n_clients=4, n_rounds=2)
```

---

## ❓ 常见问题

### Q1: 找不到训练输出文件？

**检查**:
```bash
# 确认输出目录
ls -la model/proof/

# 检查train.py是否正确导出
grep "export_proof_artifacts" train.py
```

**解决**:
- 确保运行了训练脚本
- 检查 `model/proof/` 目录权限
- 查看训练日志中的导出信息

### Q2: 证明生成失败？

**检查**:
```bash
# 查看详细错误
bash zk_run.sh ACTION=prove PROOF_TYPE=training N_CLIENTS=4 N_ROUNDS=2 2>&1 | tee error.log

# 检查文件完整性
bash zk_run.sh ACTION=list
```

**常见原因**:
- 文件路径不匹配（检查 `PROOF_DIR` 设置）
- 文件格式错误（JSON格式不正确）
- 缺少必需文件

### Q3: 如何只为特定客户端生成证明？

修改 `zk_run.sh` 或使用Python：

```python
# 只为client 0生成证明
for round_idx in range(n_rounds):
    client = 0  # 指定客户端
    
    # 检查文件
    status = zk.check_training_outputs(client, round_idx)
    
    if all(status.values()):
        # 手动调用证明生成（针对单个客户端）
        # ... 自定义逻辑
```

### Q4: 证明文件太大？

**优化建议**:
- 只生成必要的证明类型
- 定期清理旧证明
- 压缩证明文件

```bash
# 清理旧证明
rm -rf proofs/*.proof

# 压缩证明
tar -czf proofs_backup.tar.gz proofs/
```

### Q5: 如何集成到现有的训练流程？

**最小侵入式集成**:

```python
# train.py 末尾添加
if __name__ == "__main__":
    # ... 原有训练代码 ...
    
    # ✅ 添加：训练完成后生成证明
    if comm.Get_rank() == 0:
        try:
            from examples.python_integration import ProxyZKIntegration
            zk = ProxyZKIntegration()
            print("\n🔐 开始生成ZK证明...")
            zk.generate_proof(proof_type="all", n_clients=args.n_clients, n_rounds=args.n_rounds)
            zk.verify_proofs()
            print("✅ ZK证明生成完成")
        except Exception as e:
            print(f"⚠️  ZK证明生成失败: {e}")
```

---

## 📊 性能参考

| 操作 | 时间（估计） | 备注 |
|------|------------|------|
| 训练1轮（4客户端） | ~30s | 取决于数据集和模型 |
| 导出证明文件 | ~2s | 每个客户端 |
| 生成训练证明 | ~5s | 每个客户端每轮 |
| 生成推理证明 | ~10s | 每个客户端每轮 |
| 验证证明 | ~1s | 每个证明 |

**建议**:
- 小规模测试（2客户端×2轮）先验证流程
- 大规模训练可以异步生成证明
- 使用并行生成加速

---

## 📖 参考资料

- [train.py 源码](../train.py) - Python训练脚本
- [zk_run.sh 源码](../zk_run.sh) - ZK证明生成脚本
- [python_integration.py](python_integration.py) - Python集成示例
- [ProxyZK 完整文档](../FULL_COMPLETE_GUIDE.md)

---

## ✅ 检查清单

在开始集成前，确保：

- [ ] Rust环境已安装（`rustc --version`）
- [ ] ProxyZK已编译（`cargo build --release`）
- [ ] Python训练脚本可以正常运行
- [ ] `model/proof/` 目录存在
- [ ] zk_run.sh 有执行权限（`chmod +x zk_run.sh`）

集成完成后：

- [ ] 训练能正常导出所有必需文件
- [ ] 能成功生成至少一种类型的证明
- [ ] 证明能通过验证
- [ ] 证明文件保存在正确位置

---

**需要帮助？** 

- 查看示例: `python examples/python_integration.py`
- 运行测试: `bash zk_run.sh ACTION=help`
- 检查日志: `cat seed_*_client_*.txt`
