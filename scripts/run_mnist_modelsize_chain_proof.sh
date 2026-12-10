#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
N_CLIENTS="${N_CLIENTS:-4}"
N_ROUNDS="${N_ROUNDS:-100}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-250}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"

OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/mnist_modelsize_chain_proof}"
mkdir -p "${OUT_DIR}"

run_case() {
  local case_name="$1"
  local private_model="$2"
  local proxy_model="$3"
  local rust_k="$4"
  local rust_k_max="$5"

  local job_id="${case_name}_${N_ROUNDS}r_${STAMP}"
  local log_file="${OUT_DIR}/${job_id}.log"

  echo "===================================================="
  echo "[runner] case=${case_name}"
  echo "[runner] job_id=${job_id}"
  echo "[runner] private_model=${private_model}, proxy_model=${proxy_model}, k=${rust_k}..${rust_k_max}"
  echo "[runner] log=${log_file}"
  echo "===================================================="

  env \
    JOB_ID="${job_id}" \
    DATASET=mnist \
    PARTITION_TYPE=class \
    N_CLIENTS="${N_CLIENTS}" \
    N_ROUNDS="${N_ROUNDS}" \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    N_CLIENT_DATA="${N_CLIENT_DATA}" \
    PRIVATE_MODEL="${private_model}" \
    PROXY_MODEL="${proxy_model}" \
    OPTIMIZER=sgd \
    OPTIMIZER_TYPE=sgd \
    LR=0.01 \
    USE_PRIVATE_SGD=0 \
    DML_WEIGHT=0.5 \
    MAJOR_PERCENT=0.8 \
    CHAIN_USE_IPFS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS="${N_CLIENTS}" \
    ROUND_REQUIRED_CLIENTS="${N_CLIENTS}" \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=1 \
    RUST_K="${rust_k}" \
    RUST_K_MAX="${rust_k_max}" \
    VERIFY_STRICT_VK_HASH=0 \
    ONCHAIN_WRITE_RESULT=1 \
    CHAIN_NETWORK=localhost \
    PROXYZK_DISABLE_BACKWARD_CONSTRAINTS=1 \
    PROXYZK_ALLOW_BACKWARD_OUTPUT_MISMATCH=1 \
    bash run_chain_agg_verify.sh 2>&1 | tee "${log_file}"
}

# 1) 两轻量级
run_case "mnist_chain_light_light" "UltraLightCNN" "ZKFriendlyCNN" 18 18

# 2) 私有重 + 代理轻
run_case "mnist_chain_priv_heavy_proxy_light" "mlp" "ZKFriendlyCNN" 18 18

# 3) 代理重 + 私有轻
run_case "mnist_chain_proxy_heavy_priv_light" "UltraLightCNN" "mlp" 19 22

echo "[runner] 全部完成，输出目录: ${OUT_DIR}"
