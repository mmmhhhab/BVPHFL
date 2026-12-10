#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/wesad_article_suite_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests"
echo "${OUT_DIR}" > /tmp/wesad_article_suite_last_dir.txt

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

SEED="${SEED:-0}"
N_ROUNDS="${N_ROUNDS:-30}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-0.001}"
OPTIMIZER="${OPTIMIZER:-adam}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-adam}"
CHAIN_LR="${CHAIN_LR:-0.01}"
CHAIN_OPTIMIZER="${CHAIN_OPTIMIZER:-sgd}"
CHAIN_OPTIMIZER_TYPE="${CHAIN_OPTIMIZER_TYPE:-sgd}"
PRIVATE_MODEL="${PRIVATE_MODEL:-cnn1}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-1}"
NOISE_MULTIPLIER="${NOISE_MULTIPLIER:-1.0}"
L2_NORM_CLIP="${L2_NORM_CLIP:-1.0}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
CE_WEIGHT_PRIV="${CE_WEIGHT_PRIV:-0.4}"
KL_WEIGHT_PRIV="${KL_WEIGHT_PRIV:-0.2}"
MSE_WEIGHT_PRIV="${MSE_WEIGHT_PRIV:-0.4}"
CE_WEIGHT_PROXY="${CE_WEIGHT_PROXY:-0.2}"
KL_WEIGHT_PROXY="${KL_WEIGHT_PROXY:-0.4}"
MSE_WEIGHT_PROXY="${MSE_WEIGHT_PROXY:-0.4}"
TEMPERATURE="${TEMPERATURE:-2.0}"
NUM_CLASSES="${NUM_CLASSES:-2}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"
RUST_K="${RUST_K:-18}"
RUST_ROOT_K="${RUST_ROOT_K:-17}"
PROXYZK_ONCHAIN_BIN="${PROXYZK_ONCHAIN_BIN:-${ROOT_DIR}/model/target/release-no-lto/proxyzk}"

DATASET_4C="${DATASET_4C:-fed_wesad_bin_4c_paper}"
DATASET_8C="${DATASET_8C:-fed_wesad_bin_8c_paper}"
DATASET_15C="${DATASET_15C:-fed_wesad_bin_15c_paper}"

prepare_if_missing() {
  local dataset="$1"
  local n_clients="$2"
  if [[ -f "datasets/${dataset}/manifest.json" ]]; then
    log "dataset ready: ${dataset}"
    return 0
  fi
  log "prepare dataset: ${dataset} (n_clients=${n_clients})"
  python scripts/federated_datasets/prepare_fed_wesad.py \
    --out-name "${dataset}" \
    --n-clients "${n_clients}" \
    --seed "${SEED}" \
    --label-col binary_stress \
    --clean | tee -a "${OUT_DIR}/driver.log"
}

run_file_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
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
      --seed "${SEED}" \
      --partition_type class \
      --n_clients "${n_clients}" \
      --n_client_data "${N_CLIENT_DATA}" \
      --private_model_type "${PRIVATE_MODEL}" \
      --proxy_model_type "${PROXY_MODEL}" \
      --use_private_SGD "${USE_PRIVATE_SGD}" \
      --noise_multiplier "${NOISE_MULTIPLIER}" \
      --l2_norm_clip "${L2_NORM_CLIP}" \
      --optimizer "${OPTIMIZER}" \
      --optimizer_type "${OPTIMIZER_TYPE}" \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --n_epochs "${N_EPOCHS}" \
      --n_rounds "${N_ROUNDS}" \
      --batch_size "${BATCH_SIZE}" \
      --verbose 1 \
      --num_classes "${NUM_CLASSES}" \
      --ce_weight_priv "${CE_WEIGHT_PRIV}" \
      --kl_weight_priv "${KL_WEIGHT_PRIV}" \
      --mse_weight_priv "${MSE_WEIGHT_PRIV}" \
      --ce_weight_proxy "${CE_WEIGHT_PROXY}" \
      --kl_weight_proxy "${KL_WEIGHT_PROXY}" \
      --mse_weight_proxy "${MSE_WEIGHT_PROXY}" \
      --temperature "${TEMPERATURE}" \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},file,${dataset},${n_clients},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

run_chain_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local job_id="wesad_${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    N_CLIENT_DATA="${N_CLIENT_DATA}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${PRIVATE_MODEL}" \
    PROXY_MODEL="${PROXY_MODEL}" \
    OPTIMIZER="${CHAIN_OPTIMIZER}" \
    OPTIMIZER_TYPE="${CHAIN_OPTIMIZER_TYPE}" \
    LR="${CHAIN_LR}" \
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD}" \
    NOISE_MULTIPLIER="${NOISE_MULTIPLIER}" \
    L2_NORM_CLIP="${L2_NORM_CLIP}" \
    DML_WEIGHT="${DML_WEIGHT}" \
    MAJOR_PERCENT="${MAJOR_PERCENT}" \
    CE_WEIGHT_PRIV="${CE_WEIGHT_PRIV}" \
    KL_WEIGHT_PRIV="${KL_WEIGHT_PRIV}" \
    MSE_WEIGHT_PRIV="${MSE_WEIGHT_PRIV}" \
    CE_WEIGHT_PROXY="${CE_WEIGHT_PROXY}" \
    KL_WEIGHT_PROXY="${KL_WEIGHT_PROXY}" \
    MSE_WEIGHT_PROXY="${MSE_WEIGHT_PROXY}" \
    TEMPERATURE="${TEMPERATURE}" \
    SEED="${SEED}" \
    VERBOSE=1 \
    NUM_CLASSES="${NUM_CLASSES}" \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS=1 \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_PROOF_TYPE=training \
    RUST_K="${RUST_K}" \
    RUST_K_MAX="${RUST_K}" \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_K="${RUST_ROOT_K}" \
    RUST_ROUND_ROOT_K_MAX=22 \
    VERIFY_STRICT_VK_HASH=0 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_TIMEOUT=1800 \
    PROXYZK_ONCHAIN_BIN="${PROXYZK_ONCHAIN_BIN}" \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain,${dataset},${n_clients},${rc},${job_id},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  if [[ ${rc} -eq 0 ]]; then
    python scripts/supplement/export_nonrecursive_onchain_metrics.py --job-id "${job_id}" --project-root . > "${OUT_DIR}/logs/${name}_nonrec_export.log" 2>&1 || true
  fi
  return ${rc}
}

: > "${OUT_DIR}/manifests/file_cases.csv"
: > "${OUT_DIR}/manifests/chain_cases.csv"
echo "name,mode,dataset,n_clients,rc,result_dir,log_file" >> "${OUT_DIR}/manifests/file_cases.csv"
echo "name,mode,dataset,n_clients,rc,job_id,log_file" >> "${OUT_DIR}/manifests/chain_cases.csv"

prepare_if_missing "${DATASET_4C}" 4
prepare_if_missing "${DATASET_8C}" 8
prepare_if_missing "${DATASET_15C}" 15

run_file_case clean_file_dp_8c30r "${DATASET_8C}" 8 || true
run_chain_case clean_chain_dp_8c1r "${DATASET_8C}" 8 || true

run_file_case scale_clean_file_dp_4c30r "${DATASET_4C}" 4 || true
run_file_case scale_clean_file_dp_8c30r "${DATASET_8C}" 8 || true
run_file_case scale_clean_file_dp_15c30r "${DATASET_15C}" 15 || true

run_chain_case scale_clean_chain_dp_4c1r "${DATASET_4C}" 4 || true
run_chain_case scale_clean_chain_dp_8c1r "${DATASET_8C}" 8 || true
run_chain_case scale_clean_chain_dp_15c1r "${DATASET_15C}" 15 || true

log "suite completed: ${OUT_DIR}"
