#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "$0")" && pwd):${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

# -------------------------
# 基本训练与模型配置
# -------------------------
dataset='mnist'
partition_type='class'
private_model_type='EnhancedZKFriendlyCNN'   # 确保模型支持 in_channels=1
proxy_model_type='ZKFriendlyCNN'

n_clients=4
n_client_data=1000     # MNIST 更小，适当减少
batch_size=250          # 减小 batch 以稳定 DP 噪声
n_epochs=1
n_rounds=10           # MNIST 收敛快，可减少轮次

# -------------------------
# 优化器与差分隐私
# -------------------------
optimizer='adam'
lr=0.001
use_private_SGD=1
noise_multiplier=1.0
l2_norm_clip=1.0

# -------------------------
# 网格与日志控制
# -------------------------
verbose=1
seed=0
dml_weight=0.5
major_percent_search=("0.8")

# -------------------------
# 恶意节点配置
# -------------------------
malicious_clients="[]"
malicious_mode="none"
malicious_strength="0.0"
label_flip_prob="0.0"
malicious_rounds_ratio="0.0"

# 选择通信后端：file 或 chain
comm_backend="file"

echo ">>> Start experiments with dataset=${dataset}, clients=${n_clients}, rounds=${n_rounds}"

for major_percent in "${major_percent_search[@]}"; do
    echo "------ major_p=${major_percent}, seed=${seed} ------"
    mpiexec -n "${n_clients}" python run_exp.py \
        --comm_backend "${comm_backend}" \
        --dataset "${dataset}" \
        --algorithm "ProxyFL" \
        --seed "${seed}" \
        --partition_type "${partition_type}" \
        --n_clients "${n_clients}" \
        --n_client_data "${n_client_data}" \
        --private_model_type "${private_model_type}" \
        --proxy_model_type "${proxy_model_type}" \
        --use_private_SGD "${use_private_SGD}" \
        --noise_multiplier "${noise_multiplier}" \
        --l2_norm_clip "${l2_norm_clip}" \
        --optimizer "${optimizer}" \
        --lr "${lr}" \
        --dml_weight "${dml_weight}" \
        --major_percent "${major_percent}" \
        --n_epochs "${n_epochs}" \
        --n_rounds "${n_rounds}" \
        --batch_size "${batch_size}" \
        --verbose "${verbose}" \
        --malicious_clients "${malicious_clients}" \
        --malicious_mode "${malicious_mode}" \
        --malicious_strength "${malicious_strength}" \
        --label_flip_prob "${label_flip_prob}" \
        --num_classes 10 \
        --malicious_rounds_mode "ratio" \
        --malicious_rounds_ratio "${malicious_rounds_ratio}"
done

echo ">>> All experiments finished."
