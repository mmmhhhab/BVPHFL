#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/strict_compare_local4_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/payloads"
echo "${OUT_DIR}" > /tmp/strict_compare_local4_last_dir.txt

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

run_file_case(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9"
  local result_dir="${OUT_DIR}/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  mkdir -p "${result_dir}"
  log "start file case: ${name}"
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
      --seed 0 \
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
  echo "${name},file,${dataset},${n_clients},${n_client_data},${priv},${proxy},${batch},${lr},${num_classes},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifest.csv"
  log "done file case: ${name} (rc=${rc})"
}

run_chain_case(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9"
  local result_dir="${OUT_DIR}/${name}"
  local payload_dir="${OUT_DIR}/payloads/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  mkdir -p "${result_dir}" "${payload_dir}"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  log "start chain utility case: ${name}"
  set +e
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${n_clients}" python run_exp.py \
      --comm_backend chain \
      --job_id "${name}_${TS}" \
      --dataset "${dataset}" \
      --algorithm ProxyFL \
      --seed 0 \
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
  echo "${name},chain_utility,${dataset},${n_clients},${n_client_data},${priv},${proxy},${batch},${lr},${num_classes},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifest.csv"
  log "done chain utility case: ${name} (rc=${rc})"
}

run_chain_proof_case(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9" rust_k="${10}" root_k="${11}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  log "start chain proof case: ${name}"
  set +e
  env \
    JOB_ID="${name}_${TS}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
    N_EPOCHS=1 \
    BATCH_SIZE="${batch}" \
    N_CLIENT_DATA="${n_client_data}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${priv}" \
    PROXY_MODEL="${proxy}" \
    OPTIMIZER=sgd \
    OPTIMIZER_TYPE=sgd \
    LR="${lr}" \
    DML_WEIGHT=0.2 \
    MAJOR_PERCENT=0.3 \
    USE_PRIVATE_SGD=1 \
    NOISE_MULTIPLIER=1.0 \
    L2_NORM_CLIP=1.0 \
    NUM_CLASSES="${num_classes}" \
    MALICIOUS_CLIENTS='[]' \
    MALICIOUS_MODE=none \
    MALICIOUS_STRENGTH=0 \
    LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all \
    MALICIOUS_ROUNDS_RATIO=0 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    CHAIN_SIGNING_KEY="${abs_key_pattern}" \
    CHAIN_MIN_VERIFIED_CLIENTS="${n_clients}" \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    DELEGATE_STRICT=1 \
    DELEGATE_VERIFY_PROOF=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_K="${rust_k}" \
    RUST_K_MAX="${rust_k}" \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_VERIFY_LOCAL=1 \
    RUST_ROUND_ROOT_K="${root_k}" \
    RUST_ROUND_ROOT_K_MAX="$((root_k+2))" \
    RUST_PROVE_PARALLELISM=1 \
    VERIFY_STRICT_VK_HASH=0 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    HALO2_EVM_SAFE_VERIFIER=1 \
    ONCHAIN_WRITE_RESULT=0 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain_proof,${dataset},${n_clients},${n_client_data},${priv},${proxy},${batch},${lr},${num_classes},${rc},,${log_file}" >> "${OUT_DIR}/manifest.csv"
  log "done chain proof case: ${name} (rc=${rc})"
}

: > "${OUT_DIR}/manifest.csv"
echo "name,mode,dataset,n_clients,n_client_data,private_model,proxy_model,batch_size,lr,num_classes,rc,result_dir,log_file" > "${OUT_DIR}/manifest.csv"

# dataset configs: tag|dataset|display_nclients|n_client_data|priv|proxy|batch|lr|num_classes|rust_k|root_k
CASES=(
  "ninfea|fed_ninfea_8c|8|28270|cnn1|cnn1|128|0.01|2|18|18"
  "ctu|fed_ctu_uhb_ctg_8c|8|4914|cnn1|cnn1|128|0.01|2|18|18"
  "ppg|fed_ppg_dalia_female_8c|8|232|cnn1|cnn1|128|0.01|4|18|18"
  "maternal|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|32|0.05|3|18|17"
)

for row in "${CASES[@]}"; do
  IFS='|' read -r tag dataset n_clients n_client_data priv proxy batch lr num_classes rust_k root_k <<< "${row}"
  run_file_case "${tag}_proxyfl_file_30r" "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}"
  run_chain_case "${tag}_zkproxy_chain_30r" "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}"
  run_chain_proof_case "${tag}_zkproof_chain_1r" "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${rust_k}" "${root_k}"
  python scripts/supplement/summarize_strict_compare_local4.py --suite-dir "${OUT_DIR}" || true
 done

python scripts/supplement/summarize_strict_compare_local4.py --suite-dir "${OUT_DIR}"
log "strict compare suite done: ${OUT_DIR}"
