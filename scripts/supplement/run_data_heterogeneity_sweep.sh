#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# ------------------------------
# config
# ------------------------------
DATASET="${DATASET:-mnist}"
N_CLIENTS="${N_CLIENTS:-8}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"
N_ROUNDS="${N_ROUNDS:-100}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
SEED="${SEED:-0}"

PRIVATE_MODEL="${PRIVATE_MODEL:-mlp}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
OPTIMIZER="${OPTIMIZER:-adam}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-adam}"
LR="${LR:-0.001}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
PARTITION_TYPE="${PARTITION_TYPE:-class}"

# e.g. "0.3,0.6,0.9"
MAJOR_LIST="${MAJOR_LIST:-0.3,0.6,0.9}"
RUN_CHAIN_COMPARE="${RUN_CHAIN_COMPARE:-0}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/supplement_heterogeneity/run_${TS}"
mkdir -p "${OUT_DIR}"
echo "${OUT_DIR}" > /tmp/supp_hetero_last_dir.txt

log(){ echo "[$(date '+%F %T')] $*"; }

run_baseline(){
  local major="$1"; local tag="hetero_m${major//./p}_baseline"
  local log_file="${OUT_DIR}/${tag}.log"
  log "baseline start: major=${major}"
  mpiexec -n "${N_CLIENTS}" python run_exp.py \
    --comm_backend file --dataset "${DATASET}" --algorithm ProxyFL --partition_type "${PARTITION_TYPE}" \
    --n_clients "${N_CLIENTS}" --n_client_data "${N_CLIENT_DATA}" --n_rounds "${N_ROUNDS}" --n_epochs "${N_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" --private_model_type "${PRIVATE_MODEL}" --proxy_model_type "${PROXY_MODEL}" \
    --optimizer "${OPTIMIZER}" --optimizer_type "${OPTIMIZER_TYPE}" --lr "${LR}" \
    --dml_weight "${DML_WEIGHT}" --major_percent "${major}" \
    --use_private_SGD 0 --noise_multiplier 1.0 --l2_norm_clip 1.0 --seed "${SEED}" --verbose 1 \
    > "${log_file}" 2>&1
  log "baseline done: major=${major}"
}

run_chain_compare(){
  local major="$1"; local tag="hetero_m${major//./p}_chain"; local job_id="${tag}_${TS}"
  local log_file="${OUT_DIR}/${tag}.log"
  log "chain compare start: major=${major}"
  JOB_ID="${job_id}" DATASET="${DATASET}" N_CLIENTS="${N_CLIENTS}" N_CLIENT_DATA="${N_CLIENT_DATA}" N_ROUNDS="${N_ROUNDS}" N_EPOCHS="${N_EPOCHS}" \
  BATCH_SIZE="${BATCH_SIZE}" PRIVATE_MODEL="${PRIVATE_MODEL}" PROXY_MODEL="${PROXY_MODEL}" OPTIMIZER="sgd" OPTIMIZER_TYPE="sgd" \
  LR="0.01" DML_WEIGHT="${DML_WEIGHT}" MAJOR_PERCENT="${major}" \
  CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY=1 REJECT_ROUND_ON_ERROR=1 AGGREGATE_VERIFIED_ONLY=1 DELEGATE_STRICT=1 \
  RUST_PROVE_VERIFY_EACH_ROUND=1 RUST_VERIFY_EACH_ROUND=1 RUST_POST_TRAIN_PROVE_VERIFY=0 RUST_K=18 RUST_K_MAX=18 VERIFY_STRICT_VK_HASH=0 \
  ONCHAIN_WRITE_RESULT=0 bash run_chain_agg_verify.sh > "${log_file}" 2>&1
  log "chain compare done: major=${major}"
}

IFS=',' read -r -a MAJORS <<< "${MAJOR_LIST}"
for major in "${MAJORS[@]}"; do
  major="$(echo "$major" | xargs)"
  [[ -z "${major}" ]] && continue
  run_baseline "${major}"
  if [[ "${RUN_CHAIN_COMPARE}" == "1" ]]; then
    run_chain_compare "${major}"
  fi
done

log "heterogeneity sweep completed: ${OUT_DIR}"
