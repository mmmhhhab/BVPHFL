#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/wearable_scale_1632_chain_only_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

run_chain_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local n_client_data="$1"; shift
  local priv="$1"; shift
  local proxy="$1"; shift
  local noise="$1"; shift
  local n_epochs="$1"; shift
  local batch_size="$1"; shift
  local lr="$1"; shift
  local num_classes="$1"; shift
  local ce_priv="$1"; shift
  local kl_priv="$1"; shift
  local mse_priv="$1"; shift
  local ce_proxy="$1"; shift
  local kl_proxy="$1"; shift
  local mse_proxy="$1"; shift
  local temp="$1"; shift
  local rust_k="$1"; shift
  local root_k="$1"; shift
  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
    N_EPOCHS="${n_epochs}" \
    BATCH_SIZE="${batch_size}" \
    N_CLIENT_DATA="${n_client_data}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${priv}" \
    PROXY_MODEL="${proxy}" \
    OPTIMIZER=sgd \
    OPTIMIZER_TYPE=sgd \
    LR="${lr}" \
    USE_PRIVATE_SGD=1 \
    NOISE_MULTIPLIER="${noise}" \
    L2_NORM_CLIP=1.0 \
    DML_WEIGHT=0.2 \
    MAJOR_PERCENT=0.3 \
    CE_WEIGHT_PRIV="${ce_priv}" \
    KL_WEIGHT_PRIV="${kl_priv}" \
    MSE_WEIGHT_PRIV="${mse_priv}" \
    CE_WEIGHT_PROXY="${ce_proxy}" \
    KL_WEIGHT_PROXY="${kl_proxy}" \
    MSE_WEIGHT_PROXY="${mse_proxy}" \
    TEMPERATURE="${temp}" \
    SEED=0 \
    VERBOSE=1 \
    NUM_CLASSES="${num_classes}" \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS="${n_clients}" \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_PROOF_TYPE=training \
    RUST_K="${rust_k}" \
    RUST_K_MAX="${rust_k}" \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_K="${root_k}" \
    RUST_ROUND_ROOT_K_MAX=24 \
    VERIFY_STRICT_VK_HASH=0 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_TIMEOUT=2400 \
    MPI_ALLOW_OVERSUBSCRIBE=1 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain,${dataset},${n_clients},${priv},${proxy},${rc},${job_id},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  return ${rc}
}

: > "${OUT_DIR}/manifests/chain_cases.csv"
echo "name,mode,dataset,n_clients,private_model,proxy_model,rc,job_id,log_file" >> "${OUT_DIR}/manifests/chain_cases.csv"

run_chain_case pamap2_scale_clean_chain_dp_16c1r fed_pamap2_16c_scale_seed1 16 4000 mlp cnn1 1.0 1 128 0.01 12 0.4 0.2 0.4 0.0 1.0 0.0 2.0 18 17 || true
run_chain_case pamap2_scale_clean_chain_dp_32c1r fed_pamap2_32c_scale_seed1 32 4000 mlp cnn1 1.0 1 128 0.01 12 0.4 0.2 0.4 0.0 1.0 0.0 2.0 18 17 || true
run_chain_case wisdm507_scale_clean_chain_dp_16c1r fed_wisdm_watch_16c_scale 16 4244 cnn1 cnn1 0.5 2 128 0.01 18 0.4 0.2 0.4 0.2 0.4 0.4 2.0 18 17 || true
run_chain_case wisdm507_scale_clean_chain_dp_32c1r fed_wisdm_watch_32c_scale 32 4244 cnn1 cnn1 0.5 2 128 0.01 18 0.4 0.2 0.4 0.2 0.4 0.4 2.0 18 17 || true

log "all done: ${OUT_DIR}"
