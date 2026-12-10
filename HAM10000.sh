#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd):${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

#############################################
# ✅ GPU 内存优化配置
#############################################
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0

#############################################
# 可选:IPFS 配置(仅当 comm_backend=chain 时使用)
#############################################
export IPFS_HOST="${IPFS_HOST:-127.0.0.1}"
export IPFS_PORT="${IPFS_PORT:-5001}"

#############################################
# 基本训练与模型配置
#############################################
dataset='ham10000'
partition_type='class'
private_model_type='CNN2'          # MNIST 下 in_channel=1
proxy_model_type='ImprovedTinyResNet'   # 或 'ZKFriendlyCNN' 以简化证明路径

n_clients=4
n_client_data=2000
batch_size=32                       # ✅ 修改：减小batch size从128到32，避免GPU内存溢出
n_epochs=1
n_rounds=20                        # 先跑 20 轮,确认会导出完整产物

#############################################
# 优化器与差分隐私
#############################################
optimizer='adam'
optimizer_type='adam'              # ✅ 新增：用于 ZK 证明
lr=0.001
use_private_SGD=0                  # 若你本地没装 opacus,先关掉
noise_multiplier=1.0
l2_norm_clip=1.0
max_grad_norm=1.0                  # ✅ 新增：DP 参数

#############################################
# ✅ 新增：ZK 高级功能开关
#############################################
enable_signatures=false            # ECDSA 签名（需要 ecdsa 库：pip install ecdsa）
enable_privacy_trace=false         # 完整隐私轨迹（需要 privacy_utils.py）
zk_proof_dir="model/proof"         # ZK 证明产物目录

#############################################
# 其他超参
#############################################
verbose=1
seed=0
dml_weight=0.5
major_percent_list=("0.8")

#############################################
# 恶意节点配置(此处默认关闭)
#############################################
malicious_clients="[]"
malicious_mode="none"
malicious_strength="0.0"
label_flip_prob="0.0"
malicious_rounds_ratio="0.0"

#############################################
# 通信后端:file 或 chain
# - file  : 纯 MPI,本地落盘产物
# - chain : 由 train.py 内部把产物加密上 IPFS,并记录账本
#############################################
comm_backend="${COMM_BACKEND:-file}"

# 供 train.py 使用的链式上传参数(即使 file 也传,不会用到)
payload_dir="chain_payloads"
encrypt_payloads=1

#############################################
# ✅ 新增：依赖检查
#############################################
echo "=========================================="
echo "ProxyZK 联邦学习训练脚本 v2.1 (GPU优化版)"
echo "=========================================="

# 检查 Python 环境
if ! command -v python &> /dev/null; then
    echo "❌ 错误：未找到 Python"
    exit 1
fi

# 检查 MPI
if ! command -v mpiexec &> /dev/null; then
    echo "❌ 错误：未找到 mpiexec"
    echo "   请安装：apt-get install mpich"
    exit 1
fi

# ✅ 检查 GPU 可用性
echo ">>> 检查 GPU 状态..."
if python -c "import torch; print(f'GPU 可用: {torch.cuda.is_available()}'); print(f'GPU 数量: {torch.cuda.device_count()}'); [print(f'  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB)') for i in range(torch.cuda.device_count())]" 2>/dev/null; then
    echo "✅ GPU 检查完成"
else
    echo "⚠️  警告：无法检测到 GPU，将使用 CPU 训练（速度较慢）"
fi

# 检查高级功能依赖
if [[ "${enable_signatures}" == "true" ]]; then
    echo "✅ ECDSA 签名已启用"
    if ! python -c "import ecdsa" 2>/dev/null; then
        echo "⚠️  警告：未安装 ecdsa 库"
        echo "   请安装：pip install ecdsa"
        echo "   签名功能将被跳过"
        enable_signatures=false
    fi
fi

if [[ "${enable_privacy_trace}" == "true" ]]; then
    echo "✅ 隐私轨迹导出已启用"
    if [[ ! -f "privacy_utils.py" ]]; then
        echo "⚠️  警告：未找到 privacy_utils.py"
        echo "   隐私轨迹功能将受限"
    fi
fi

if [[ "${use_private_SGD}" -eq 1 ]]; then
    echo "✅ DP-SGD 已启用"
    if ! python -c "import opacus" 2>/dev/null; then
        echo "⚠️  警告：未安装 opacus 库"
        echo "   请安装：pip install opacus"
        echo "   DP 功能将不可用"
    fi
fi

echo ">>> 实验配置:"
echo "    数据集: ${dataset}"
echo "    客户端数: ${n_clients}"
echo "    训练轮次: ${n_rounds}"
echo "    Batch Size: ${batch_size} (已优化)"
echo "    通信后端: ${comm_backend}"
echo "    ZK 产物目录: ${zk_proof_dir}"
echo "    GPU 内存优化: 已启用"

if [[ "${comm_backend}" == "chain" ]]; then
  echo ">>> 使用 IPFS: ${IPFS_HOST}:${IPFS_PORT}"
  echo "    (请确保已启动: ipfs daemon)"
fi

echo "=========================================="

#############################################
# 主训练循环
#############################################
for major_percent in "${major_percent_list[@]}"; do
  echo ""
  echo "------ major_p=${major_percent}, seed=${seed} ------"

  # ✅ 构建完整的参数列表
  train_args=(
    --comm_backend "${comm_backend}"
    --dataset "${dataset}"
    --algorithm "ProxyFL"
    --seed "${seed}"
    --partition_type "${partition_type}"
    --n_clients "${n_clients}"
    --n_client_data "${n_client_data}"
    --private_model_type "${private_model_type}"
    --proxy_model_type "${proxy_model_type}"
    --use_private_SGD "${use_private_SGD}"
    --noise_multiplier "${noise_multiplier}"
    --l2_norm_clip "${l2_norm_clip}"
    --max_grad_norm "${max_grad_norm}"
    --optimizer "${optimizer}"
    --optimizer_type "${optimizer_type}"
    --lr "${lr}"
    --dml_weight "${dml_weight}"
    --major_percent "${major_percent}"
    --n_epochs "${n_epochs}"
    --n_rounds "${n_rounds}"
    --batch_size "${batch_size}"
    --verbose "${verbose}"
    --malicious_clients "${malicious_clients}"
    --malicious_mode "${malicious_mode}"
    --malicious_strength "${malicious_strength}"
    --label_flip_prob "${label_flip_prob}"
    --num_classes 10
    --malicious_rounds_mode "ratio"
    --malicious_rounds_ratio "${malicious_rounds_ratio}"
    --payload_dir "${payload_dir}"
    --ipfs_host "${IPFS_HOST}"
    --ipfs_port "${IPFS_PORT}"
    --encrypt_payloads "${encrypt_payloads}"
    --zk_proof_dir "${zk_proof_dir}"
  )

  # ✅ 添加高级功能参数
  if [[ "${enable_signatures}" == "true" ]]; then
    train_args+=(--enable_signatures)
  fi

  if [[ "${enable_privacy_trace}" == "true" ]]; then
    train_args+=(--enable_privacy_trace)
  fi

  # 执行训练
  echo ">>> 开始训练（使用优化的 trainer.py）..."
  mpiexec -n "${n_clients}" python run_exp.py "${train_args[@]}"

  # ✅ 训练完成后的检查
  echo ""
  echo ">>> 训练完成，检查产物..."

  if [[ -d "${zk_proof_dir}" ]]; then
    onnx_count=$(find "${zk_proof_dir}" -name "*.onnx" | wc -l)
    grad_count=$(find "${zk_proof_dir}" -name "*_gradients.json" | wc -l)
    weight_old_count=$(find "${zk_proof_dir}" -name "*_weights_old.json" | wc -l)
    weight_new_count=$(find "${zk_proof_dir}" -name "*_weights_new.json" | wc -l)
    message_count=$(find "${zk_proof_dir}" -name "*_message.json" | wc -l)

    echo "    ✅ ONNX 模型: ${onnx_count} 个"
    echo "    ✅ 梯度文件: ${grad_count} 个"
    echo "    ✅ 训练前权重: ${weight_old_count} 个"
    echo "    ✅ 训练后权重: ${weight_new_count} 个"
    echo "    ✅ MPI 消息: ${message_count} 个"

    if [[ "${use_private_SGD}" -eq 1 ]]; then
      budget_count=$(find "${zk_proof_dir}" -name "*_privacy_budget.json" | wc -l)
      dp_count=$(find "${zk_proof_dir}" -name "*_dp_params.json" | wc -l)
      echo "    ✅ 隐私预算: ${budget_count} 个"
      echo "    ✅ DP 参数: ${dp_count} 个"
    fi

    if [[ "${enable_signatures}" == "true" ]]; then
      sig_count=$(find "${zk_proof_dir}" -name "*_signature.json" | wc -l)
      echo "    ✅ ECDSA 签名: ${sig_count} 个"
    fi
  else
    echo "    ❌ 未找到产物目录: ${zk_proof_dir}"
  fi
done

echo ""
echo "=========================================="
echo ">>> 所有实验完成！"
echo "=========================================="

#############################################
# ✅ 新增：详细的产物说明和 Rust 命令示例
#############################################
echo ""
echo "📁 ZK 证明产物位置: ${zk_proof_dir}/"
echo ""
echo "📝 基础证明文件（每轮每客户端）:"
echo "   • model_client{rank}_round{r}.onnx          - ONNX 模型"
echo "   • input_client{rank}_round{r}.json          - 推理输入"
echo "   • calibration_client{rank}_round{r}.json    - 校准数据"
echo "   • teacher_logits_client{rank}_round{r}.json - 教师 logits"
echo "   • dp_noise_client{rank}_round{r}.json       - DP 噪声"
echo "   • noisy_logits_client{rank}_round{r}.json   - 加噪 logits"
echo ""
echo "📝 训练证明文件（新增）:"
echo "   • round_{r}_client_{rank}_gradients.json    - 梯度"
echo "   • round_{r}_client_{rank}_weights_old.json  - 训练前权重"
echo "   • round_{r}_client_{rank}_weights_new.json  - 训练后权重"
echo "   • round_{r}_client_{rank}_message.json      - MPI 消息"

if [[ "${use_private_SGD}" -eq 1 ]]; then
echo ""
echo "📝 DP 证明文件:"
echo "   • round_{r}_client_{rank}_privacy_budget.json - 隐私预算"
echo "   • round_{r}_client_{rank}_dp_params.json      - DP 参数"
echo "   • privacy_trace_full.json                     - 完整轨迹（全局）"
fi

if [[ "${enable_signatures}" == "true" ]]; then
echo ""
echo "📝 ECDSA 签名文件:"
echo "   • round_{r}_client_{rank}_signature.json      - 签名"
fi

echo ""
echo "=========================================="
echo "🚀 下一步：使用 Rust 生成零知识证明"
echo "=========================================="
echo ""
echo "前提：确保 ProxyZK Rust 工具已编译"
echo "  cd /path/to/proxyzk"
echo "  cargo build --release"
echo ""
echo "示例命令（以 Client 0, Round 0 为例）："
echo ""
echo "# 1️⃣ 生成训练证明（使用 Poseidon 哈希）"
echo "proxyzk prove-training \\"
echo "    --onnx ${zk_proof_dir}/model_client0_round0.onnx \\"
echo "    --weights-old ${zk_proof_dir}/round_0_client_0_weights_old.json \\"
echo "    --gradients ${zk_proof_dir}/round_0_client_0_gradients.json \\"
echo "    --weights-new ${zk_proof_dir}/round_0_client_0_weights_new.json \\"
echo "    --optimizer ${optimizer_type} \\"
echo "    --use-poseidon \\"
echo "    --k 17 \\"
echo "    --out proof_training_r0_c0.bin"
echo ""

if [[ "${use_private_SGD}" -eq 1 ]]; then
echo "# 2️⃣ 生成 DP 证明"
echo "proxyzk prove-dp \\"
echo "    --privacy-budget ${zk_proof_dir}/round_0_client_0_privacy_budget.json \\"
echo "    --dp-params ${zk_proof_dir}/round_0_client_0_dp_params.json \\"
echo "    --gradients ${zk_proof_dir}/round_0_client_0_gradients.json \\"
echo "    --use-poseidon \\"
echo "    --k 17 \\"
echo "    --out proof_dp_r0_c0.bin"
echo ""
fi

echo "# 3️⃣ 生成通信证明"
if [[ "${enable_signatures}" == "true" ]]; then
echo "proxyzk prove-communication \\"
echo "    --message ${zk_proof_dir}/round_0_client_0_message.json \\"
echo "    --signature ${zk_proof_dir}/round_0_client_0_signature.json \\"
echo "    --topology ring \\"
echo "    --n-nodes ${n_clients} \\"
echo "    --verify-ecdsa \\"
echo "    --k 17 \\"
echo "    --out proof_comm_r0_c0.bin"
else
echo "proxyzk prove-communication \\"
echo "    --message ${zk_proof_dir}/round_0_client_0_message.json \\"
echo "    --topology ring \\"
echo "    --n-nodes ${n_clients} \\"
echo "    --k 17 \\"
echo "    --out proof_comm_r0_c0.bin"
fi
echo ""

echo "# 4️⃣ 递归聚合所有证明（压缩 96%）"
echo "proxyzk aggregate \\"
echo "    --proof-dir ${zk_proof_dir} \\"
echo "    --output final_proof.bin \\"
echo "    --strategy hierarchical \\"
echo "    --k 19"
echo ""

echo "# 5️⃣ 验证聚合证明"
echo "proxyzk verify \\"
echo "    --proof final_proof.bin \\"
echo "    --k 19"
echo ""

echo "=========================================="
echo "📖 完整文档："
echo "   • 快速开始: QUICK_START.md"
echo "   • 高级功能: ADVANCED_FEATURES_GUIDE.md"
echo "   • 完整方案: DP_AND_ADVANCED_FEATURES.md"
echo "=========================================="
echo ""
echo "🎉 祝你使用愉快！"
echo ""
echo "=========================================="
echo "⚠️  GPU 内存优化提示："
echo "=========================================="
echo "如果仍然遇到内存问题，可以尝试："
echo "  1. 进一步减小 batch_size (当前: ${batch_size})"
echo "  2. 减少 n_client_data (当前: ${n_client_data})"
echo "  3. 使用 CPU 训练: 在代码中设置 device='cpu'"
echo "  4. 使用单个客户端测试: mpiexec -n 1 python run_exp.py ..."
echo "=========================================="