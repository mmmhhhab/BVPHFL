#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-results/strict_compare_local4_multiseed_${TS}}"
SEEDS="${SEEDS:-1 2}"
mkdir -p "${OUT_ROOT}"
echo "${OUT_ROOT}" > /tmp/strict_compare_local4_multiseed_last_dir.txt

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_ROOT}/driver.log"
}

run_file_case(){
  local out_dir="$1" seed="$2" name="$3" dataset="$4" n_clients="$5" n_client_data="$6" priv="$7" proxy="$8" batch="$9" lr="${10}" num_classes="${11}"
  local result_dir="${out_dir}/${name}"
  local log_file="${out_dir}/logs/${name}.log"
  mkdir -p "${result_dir}" "${out_dir}/logs"
  log "[seed=${seed}] start file case: ${name}"
  set +e
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${n_clients}" python run_exp.py \
      --comm_backend file \
      --dataset "${dataset}" \
      --algorithm ProxyFL \
      --seed "${seed}" \
      --partition_type class \
      --n_clients "${n_clients}" \
      --n_client_data "${n_client_data}" \
      --private_model_type "${priv}" \
      --proxy_model_type "${proxy}" \
      --use_private_SGD 1 \
      --noise_multiplier 1.0 \
      --l2_norm_clip 1.0 \
      --optimizer sgd \
      --optimizer_type sgd \
      --lr "${lr}" \
      --dml_weight 0.2 \
      --major_percent 0.3 \
      --n_epochs 1 \
      --n_rounds 30 \
      --batch_size "${batch}" \
      --verbose 1 \
      --file_gradient_aggregation 0 \
      --malicious_clients '[]' \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --num_classes "${num_classes}" \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 0.0 \
      --ce_weight_priv 0.0 \
      --kl_weight_priv 1.0 \
      --mse_weight_priv 0.0 \
      --ce_weight_proxy 0.2 \
      --kl_weight_proxy 0.4 \
      --mse_weight_proxy 0.4 \
      --temperature 2.0 \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${seed},${name},file,${dataset},${n_clients},${n_client_data},${priv},${proxy},${batch},${lr},${num_classes},${rc},${result_dir},${log_file}" >> "${out_dir}/manifest.csv"
  log "[seed=${seed}] done file case: ${name} (rc=${rc})"
}

run_chain_case(){
  local out_dir="$1" seed="$2" name="$3" dataset="$4" n_clients="$5" n_client_data="$6" priv="$7" proxy="$8" batch="$9" lr="${10}" num_classes="${11}"
  local result_dir="${out_dir}/${name}"
  local payload_dir="${out_dir}/payloads/${name}"
  local log_file="${out_dir}/logs/${name}.log"
  mkdir -p "${result_dir}" "${payload_dir}" "${out_dir}/logs"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  log "[seed=${seed}] start chain case: ${name}"
  set +e
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${n_clients}" python run_exp.py \
      --comm_backend chain \
      --job_id "${name}_seed${seed}_${TS}" \
      --dataset "${dataset}" \
      --algorithm ProxyFL \
      --seed "${seed}" \
      --partition_type class \
      --n_clients "${n_clients}" \
      --n_client_data "${n_client_data}" \
      --private_model_type "${priv}" \
      --proxy_model_type "${proxy}" \
      --use_private_SGD 1 \
      --noise_multiplier 1.0 \
      --l2_norm_clip 1.0 \
      --optimizer sgd \
      --optimizer_type sgd \
      --lr "${lr}" \
      --dml_weight 0.2 \
      --major_percent 0.3 \
      --n_epochs 1 \
      --n_rounds 30 \
      --batch_size "${batch}" \
      --verbose 1 \
      --file_gradient_aggregation 0 \
      --malicious_clients '[]' \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --num_classes "${num_classes}" \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 0.0 \
      --ce_weight_priv 0.0 \
      --kl_weight_priv 1.0 \
      --mse_weight_priv 0.0 \
      --ce_weight_proxy 0.2 \
      --kl_weight_proxy 0.4 \
      --mse_weight_proxy 0.4 \
      --temperature 2.0 \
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
  echo "${seed},${name},chain_utility,${dataset},${n_clients},${n_client_data},${priv},${proxy},${batch},${lr},${num_classes},${rc},${result_dir},${log_file}" >> "${out_dir}/manifest.csv"
  log "[seed=${seed}] done chain case: ${name} (rc=${rc})"
}

CASES=(
  "ninfea|fed_ninfea_8c|8|28270|cnn1|cnn1|128|0.01|2"
  "ctu|fed_ctu_uhb_ctg_8c|8|4914|cnn1|cnn1|128|0.01|2"
  "ppg|fed_ppg_dalia_female_8c|8|232|cnn1|cnn1|128|0.01|4"
  "maternal|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|32|0.05|3"
)

for seed in ${SEEDS}; do
  SEED_DIR="${OUT_ROOT}/seed_${seed}"
  mkdir -p "${SEED_DIR}"
  echo "seed,name,mode,dataset,n_clients,n_client_data,private_model,proxy_model,batch_size,lr,num_classes,rc,result_dir,log_file" > "${SEED_DIR}/manifest.csv"
  for row in "${CASES[@]}"; do
    IFS='|' read -r tag dataset n_clients n_client_data priv proxy batch lr num_classes <<< "${row}"
    run_file_case "${SEED_DIR}" "${seed}" "${tag}_proxyfl_file_30r" "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}"
    run_chain_case "${SEED_DIR}" "${seed}" "${tag}_zkproxy_chain_30r" "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}"
  done
done

log "multi-seed (${SEEDS}) utility runs done: ${OUT_ROOT}"
