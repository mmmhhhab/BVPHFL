#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# ------------------------------
# Common config (override by env)
# ------------------------------
N_CLIENTS="${N_CLIENTS:-4}"
N_ROUNDS="${N_ROUNDS:-50}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
PER_CLIENT_TRAIN="${PER_CLIENT_TRAIN:-800}"
SEED="${SEED:-0}"

PRIVATE_MODEL="${PRIVATE_MODEL:-cnn1}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"

RUN_BASELINE="${RUN_BASELINE:-1}"
RUN_CHAIN="${RUN_CHAIN:-1}"
RUN_DATASETS="${RUN_DATASETS:-iotar,casas,wisdm,pamap2}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/supplement_cross_sensor/run_${TS}"
mkdir -p "${OUT_DIR}"
echo "${OUT_DIR}" > /tmp/supp_cross_sensor_last_dir.txt

log(){ echo "[$(date '+%F %T')] $*"; }

prepare_iotar(){
  python scripts/federated_datasets/prepare_fed_uci_har.py \
    --out-name fed_iot_activity_4c --n-clients "${N_CLIENTS}" --seed "${SEED}" --clean
}

prepare_casas(){
  python scripts/federated_datasets/prepare_fed_casas_prompting.py \
    --out-name fed_casas_prompting_4c --n-clients "${N_CLIENTS}" --per-client-train "${PER_CLIENT_TRAIN}" \
    --label-col activityID --seed "${SEED}" --clean
}

prepare_wisdm(){
  python scripts/federated_datasets/prepare_fed_wisdm.py \
    --out-name fed_wisdm_4c --n-clients "${N_CLIENTS}" --seed "${SEED}" \
    --window-size 200 --window-step 100 --max-windows-per-user 1200 --clean
}

prepare_pamap2(){
  if [[ -f datasets/fed_pamap2_4c/manifest.json ]]; then
    log "reuse existing datasets/fed_pamap2_4c"
    return
  fi
  python scripts/federated_datasets/prepare_fed_pamap2.py \
    --out-name fed_pamap2_4c --n-clients "${N_CLIENTS}" --seed "${SEED}" \
    --window-size 15 --window-step 7 --max-windows-per-subject 4000 --clean
}

run_baseline(){
  local dataset="$1"; local tag="$2"
  local log_file="${OUT_DIR}/${tag}.log"
  log "baseline start: ${tag}"
  mpiexec -n "${N_CLIENTS}" python run_exp.py \
    --comm_backend file --dataset "${dataset}" --algorithm ProxyFL --partition_type class \
    --n_clients "${N_CLIENTS}" --n_client_data "${PER_CLIENT_TRAIN}" --n_rounds "${N_ROUNDS}" --n_epochs "${N_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" --private_model_type "${PRIVATE_MODEL}" --proxy_model_type "${PROXY_MODEL}" \
    --optimizer "${OPTIMIZER}" --optimizer_type "${OPTIMIZER_TYPE}" --lr "${LR}" \
    --dml_weight "${DML_WEIGHT}" --major_percent "${MAJOR_PERCENT}" \
    --use_private_SGD 0 --noise_multiplier 1.0 --l2_norm_clip 1.0 --seed "${SEED}" --verbose 1 \
    > "${log_file}" 2>&1
  log "baseline done: ${tag}"
}

run_chain(){
  local dataset="$1"; local tag="$2"; local job_id="${tag}_${TS}"
  local log_file="${OUT_DIR}/${tag}.log"
  log "chain start: ${tag}"
  JOB_ID="${job_id}" DATASET="${dataset}" N_CLIENTS="${N_CLIENTS}" N_ROUNDS="${N_ROUNDS}" N_EPOCHS="${N_EPOCHS}" \
  BATCH_SIZE="${BATCH_SIZE}" N_CLIENT_DATA="${PER_CLIENT_TRAIN}" PRIVATE_MODEL="${PRIVATE_MODEL}" PROXY_MODEL="${PROXY_MODEL}" \
  OPTIMIZER="${OPTIMIZER}" OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" LR="${LR}" DML_WEIGHT="${DML_WEIGHT}" MAJOR_PERCENT="${MAJOR_PERCENT}" \
  CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY=1 REJECT_ROUND_ON_ERROR=1 AGGREGATE_VERIFIED_ONLY=1 DELEGATE_STRICT=1 \
  RUST_PROVE_VERIFY_EACH_ROUND=1 RUST_VERIFY_EACH_ROUND=1 RUST_POST_TRAIN_PROVE_VERIFY=0 RUST_K=18 RUST_K_MAX=18 VERIFY_STRICT_VK_HASH=0 \
  ONCHAIN_WRITE_RESULT=0 bash run_chain_agg_verify.sh > "${log_file}" 2>&1
  log "chain done: ${tag}"
}

contains_dataset(){
  local name="$1"
  [[ ",${RUN_DATASETS}," == *",${name},"* ]]
}

if contains_dataset iotar; then
  log "prepare dataset: iotar"
  prepare_iotar
  [[ "${RUN_BASELINE}" == "1" ]] && run_baseline fed_iot_activity_4c cross_iotar_baseline
  [[ "${RUN_CHAIN}" == "1" ]] && run_chain fed_iot_activity_4c cross_iotar_chain
fi

if contains_dataset casas; then
  log "prepare dataset: casas"
  prepare_casas
  [[ "${RUN_BASELINE}" == "1" ]] && run_baseline fed_casas_prompting_4c cross_casas_baseline
  [[ "${RUN_CHAIN}" == "1" ]] && run_chain fed_casas_prompting_4c cross_casas_chain
fi

if contains_dataset wisdm; then
  log "prepare dataset: wisdm"
  prepare_wisdm
  [[ "${RUN_BASELINE}" == "1" ]] && run_baseline fed_wisdm_4c cross_wisdm_baseline
  [[ "${RUN_CHAIN}" == "1" ]] && run_chain fed_wisdm_4c cross_wisdm_chain
fi

if contains_dataset pamap2; then
  log "prepare dataset: pamap2"
  prepare_pamap2
  [[ "${RUN_BASELINE}" == "1" ]] && run_baseline fed_pamap2_4c cross_pamap2_baseline
  [[ "${RUN_CHAIN}" == "1" ]] && run_chain fed_pamap2_4c cross_pamap2_chain
fi

log "cross-sensor suite completed: ${OUT_DIR}"
