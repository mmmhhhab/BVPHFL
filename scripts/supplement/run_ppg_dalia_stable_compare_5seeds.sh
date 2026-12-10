#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-results/ppg_dalia_stable_compare_5seeds_${TS}}"
SEEDS="${SEEDS:-0 1 2 3 4}"
mkdir -p "${OUT_ROOT}"

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_ROOT}/driver.log"
}

# PPG-DaLiA (female-only) 专用稳定参数
DATASET="fed_ppg_dalia_female_8c"
N_CLIENTS=8
N_CLIENT_DATA=232
PRIVATE_MODEL="cnn2"
PROXY_MODEL="cnn2"
BATCH=16
LR=0.001
N_EPOCHS=3
N_ROUNDS=50
NUM_CLASSES=4

DP_ON=0
NOISE=0.0
CLIP=1.0
DML_WEIGHT=0.1
MAJOR_PERCENT=0.3
CLASS_BALANCE_MODE="both"
CLASS_BALANCE_POWER="0.7"
CE_PRIV=0.8
KL_PRIV=0.2
MSE_PRIV=0.0
CE_PROXY=0.8
KL_PROXY=0.2
MSE_PROXY=0.0
TEMPERATURE=1.5

run_file_case(){
  local out_dir="$1" seed="$2"
  local name="ppg_proxyfl_file_50r_stable"
  local result_dir="${out_dir}/${name}"
  local log_file="${out_dir}/logs/${name}.log"
  mkdir -p "${result_dir}" "${out_dir}/logs"
  log "[seed=${seed}] start file case: ${name}"
  set +e
  CLASS_BALANCE_POWER_PPG="${CLASS_BALANCE_POWER}" \
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${N_CLIENTS}" python run_exp.py \
      --comm_backend file \
      --dataset "${DATASET}" \
      --algorithm ProxyFL \
      --seed "${seed}" \
      --partition_type class \
      --n_clients "${N_CLIENTS}" \
      --n_client_data "${N_CLIENT_DATA}" \
      --private_model_type "${PRIVATE_MODEL}" \
      --proxy_model_type "${PROXY_MODEL}" \
      --use_private_SGD "${DP_ON}" \
      --noise_multiplier "${NOISE}" \
      --l2_norm_clip "${CLIP}" \
      --optimizer adam \
      --optimizer_type adam \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --n_epochs "${N_EPOCHS}" \
      --n_rounds "${N_ROUNDS}" \
      --batch_size "${BATCH}" \
      --verbose 1 \
      --file_gradient_aggregation 0 \
      --malicious_clients '[]' \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --num_classes "${NUM_CLASSES}" \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 0.0 \
      --class_balance_mode "${CLASS_BALANCE_MODE}" \
      --class_balance_power "${CLASS_BALANCE_POWER}" \
      --ce_weight_priv "${CE_PRIV}" \
      --kl_weight_priv "${KL_PRIV}" \
      --mse_weight_priv "${MSE_PRIV}" \
      --ce_weight_proxy "${CE_PROXY}" \
      --kl_weight_proxy "${KL_PROXY}" \
      --mse_weight_proxy "${MSE_PROXY}" \
      --temperature "${TEMPERATURE}" \
      --zk_proof_dir "${result_dir}/proof_artifacts" \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${seed},ProxyFL,file,${rc},${result_dir},${log_file}" >> "${out_dir}/manifest.csv"
  log "[seed=${seed}] done file case: ${name} (rc=${rc})"
}

run_chain_case(){
  local out_dir="$1" seed="$2"
  local name="ppg_zkproxy_chain_50r_stable"
  local result_dir="${out_dir}/${name}"
  local payload_dir="${out_dir}/payloads/${name}"
  local log_file="${out_dir}/logs/${name}.log"
  mkdir -p "${result_dir}" "${payload_dir}" "${out_dir}/logs"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  log "[seed=${seed}] start chain case: ${name}"
  set +e
  CLASS_BALANCE_POWER_PPG="${CLASS_BALANCE_POWER}" \
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${N_CLIENTS}" python run_exp.py \
      --comm_backend chain \
      --job_id "${name}_seed${seed}_${TS}" \
      --dataset "${DATASET}" \
      --algorithm ProxyFL \
      --seed "${seed}" \
      --partition_type class \
      --n_clients "${N_CLIENTS}" \
      --n_client_data "${N_CLIENT_DATA}" \
      --private_model_type "${PRIVATE_MODEL}" \
      --proxy_model_type "${PROXY_MODEL}" \
      --use_private_SGD "${DP_ON}" \
      --noise_multiplier "${NOISE}" \
      --l2_norm_clip "${CLIP}" \
      --optimizer adam \
      --optimizer_type adam \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --n_epochs "${N_EPOCHS}" \
      --n_rounds "${N_ROUNDS}" \
      --batch_size "${BATCH}" \
      --verbose 1 \
      --file_gradient_aggregation 0 \
      --malicious_clients '[]' \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --num_classes "${NUM_CLASSES}" \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 0.0 \
      --class_balance_mode "${CLASS_BALANCE_MODE}" \
      --class_balance_power "${CLASS_BALANCE_POWER}" \
      --ce_weight_priv "${CE_PRIV}" \
      --kl_weight_priv "${KL_PRIV}" \
      --mse_weight_priv "${MSE_PRIV}" \
      --ce_weight_proxy "${CE_PROXY}" \
      --kl_weight_proxy "${KL_PROXY}" \
      --mse_weight_proxy "${MSE_PROXY}" \
      --temperature "${TEMPERATURE}" \
      --zk_proof_dir "${result_dir}/proof_artifacts" \
      --payload_dir "${payload_dir}" \
      --chain_use_ipfs 0 \
      --encrypt_payloads 0 \
      --chain_require_zk_verify 0 \
      --chain_gradient_timeout 1800 \
      --chain_gradient_poll_interval 0.5 \
      --chain_min_verified_clients 1 \
      --chain_signing_key "${abs_key_pattern}" \
      --chain_require_signature 0 \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${seed},ZKProxy,chain_utility,${rc},${result_dir},${log_file}" >> "${out_dir}/manifest.csv"
  log "[seed=${seed}] done chain case: ${name} (rc=${rc})"
}

echo "seed,mode,backend,rc,result_dir,log_file" > "${OUT_ROOT}/manifest.csv"
cat > "${OUT_ROOT}/config.env" <<CFG
DATASET=${DATASET}
N_CLIENTS=${N_CLIENTS}
N_CLIENT_DATA=${N_CLIENT_DATA}
PRIVATE_MODEL=${PRIVATE_MODEL}
PROXY_MODEL=${PROXY_MODEL}
BATCH=${BATCH}
LR=${LR}
N_EPOCHS=${N_EPOCHS}
N_ROUNDS=${N_ROUNDS}
NUM_CLASSES=${NUM_CLASSES}
DP_ON=${DP_ON}
NOISE=${NOISE}
CLIP=${CLIP}
DML_WEIGHT=${DML_WEIGHT}
MAJOR_PERCENT=${MAJOR_PERCENT}
CLASS_BALANCE_MODE=${CLASS_BALANCE_MODE}
CLASS_BALANCE_POWER=${CLASS_BALANCE_POWER}
CE_PRIV=${CE_PRIV}
KL_PRIV=${KL_PRIV}
MSE_PRIV=${MSE_PRIV}
CE_PROXY=${CE_PROXY}
KL_PROXY=${KL_PROXY}
MSE_PROXY=${MSE_PROXY}
TEMPERATURE=${TEMPERATURE}
SEEDS=${SEEDS}
CFG

for seed in ${SEEDS}; do
  SEED_DIR="${OUT_ROOT}/seed_${seed}"
  mkdir -p "${SEED_DIR}"
  run_file_case "${SEED_DIR}" "${seed}"
  run_chain_case "${SEED_DIR}" "${seed}"
done

log "ppg stable 5-seed compare done: ${OUT_ROOT}"
