#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

SUITE_DIR="${1:-}"
if [[ -z "${SUITE_DIR}" ]]; then
  echo "usage: $0 <suite_dir>" >&2
  exit 2
fi
if [[ ! -d "${SUITE_DIR}" ]]; then
  echo "[ERROR] suite dir not found: ${SUITE_DIR}" >&2
  exit 2
fi
MANIFEST="${SUITE_DIR}/manifest.csv"
if [[ ! -f "${MANIFEST}" ]]; then
  echo "[ERROR] manifest not found: ${MANIFEST}" >&2
  exit 2
fi

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${SUITE_DIR}/repair.log"
}

cleanup_space(){
  log "cleanup transient proof/tmp artifacts"
  find model/proof -type f -delete 2>/dev/null || true
  rm -rf /tmp/ompi.* /tmp/openmpi-sessions-* 2>/dev/null || true
  sync || true
  df -h / | tee -a "${SUITE_DIR}/repair.log"
}

backup_log(){
  local f="$1"
  if [[ -f "${f}" ]]; then
    mv "${f}" "${f}.bak.$(date +%H%M%S)"
  fi
}

append_manifest(){
  echo "$1,$2,$3,$4,$5,$6,$7,$8,$9,${10},${11},${12},${13}" >> "${MANIFEST}"
}

run_file_case(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9"
  local result_dir="${SUITE_DIR}/${name}"
  local log_file="${SUITE_DIR}/logs/${name}.log"
  mkdir -p "${result_dir}"
  rm -rf "${result_dir}"
  mkdir -p "${result_dir}"
  backup_log "${log_file}"
  log "rerun file case: ${name}"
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
  append_manifest "${name}" file "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${rc}" "${result_dir}" "${log_file}"
  log "done rerun file case: ${name} (rc=${rc})"
}

run_chain_case(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9"
  local result_dir="${SUITE_DIR}/${name}"
  local payload_dir="${SUITE_DIR}/payloads/${name}"
  local log_file="${SUITE_DIR}/logs/${name}.log"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  rm -rf "${result_dir}" "${payload_dir}"
  mkdir -p "${result_dir}" "${payload_dir}"
  backup_log "${log_file}"
  log "rerun chain utility case: ${name}"
  set +e
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${n_clients}" python run_exp.py \
      --comm_backend chain \
      --job_id "${name}_repair" \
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
  append_manifest "${name}" chain_utility "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${rc}" "${result_dir}" "${log_file}"
  log "done rerun chain utility case: ${name} (rc=${rc})"
}

run_chain_proof_case(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9" rust_k="${10}" root_k="${11}"
  local log_file="${SUITE_DIR}/logs/${name}.log"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  backup_log "${log_file}"
  rm -rf "results/chain_agg_verify/${name}_repair" "chain_payloads/${name}_repair"
  log "rerun chain proof case: ${name}"
  set +e
  env \
    JOB_ID="${name}_repair" \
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
  append_manifest "${name}" chain_proof "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${rc}" "" "${log_file}"
  log "done rerun chain proof case: ${name} (rc=${rc})"
}

cleanup_space

need_ppg_proof=0
need_m_file=0
need_m_chain=0
need_m_proof=1
while IFS=, read -r name mode dataset n_clients n_client_data private_model proxy_model batch_size lr num_classes rc result_dir log_file; do
  [[ "${name}" == "name" ]] && continue
  if [[ "${name}" == "ppg_zkproof_chain_1r" && "${rc}" != "0" ]]; then need_ppg_proof=1; fi
  if [[ "${name}" == "maternal_proxyfl_file_30r" && "${rc}" != "0" ]]; then need_m_file=1; fi
  if [[ "${name}" == "maternal_zkproxy_chain_30r" && "${rc}" != "0" ]]; then need_m_chain=1; fi
  if [[ "${name}" == "maternal_zkproof_chain_1r" && "${rc}" == "0" ]]; then need_m_proof=0; fi
  if [[ "${name}" == "maternal_zkproof_chain_1r" && "${rc}" != "0" ]]; then need_m_proof=1; fi
done < "${MANIFEST}"

if [[ "${need_ppg_proof}" == "1" ]]; then
  run_chain_proof_case ppg_zkproof_chain_1r fed_ppg_dalia_female_8c 8 232 cnn1 cnn1 128 0.01 4 18 18
fi
if [[ "${need_m_file}" == "1" ]]; then
  run_file_case maternal_proxyfl_file_30r fed_maternal_health_4c 4 205 HeartMLP HeartMLP 32 0.05 3
fi
if [[ "${need_m_chain}" == "1" ]]; then
  run_chain_case maternal_zkproxy_chain_30r fed_maternal_health_4c 4 205 HeartMLP HeartMLP 32 0.05 3
fi
if [[ "${need_m_proof}" == "1" ]]; then
  run_chain_proof_case maternal_zkproof_chain_1r fed_maternal_health_4c 4 205 HeartMLP HeartMLP 32 0.05 3 18 17
fi

python scripts/supplement/summarize_strict_compare_local4.py --suite-dir "${SUITE_DIR}"
log "repair complete"
