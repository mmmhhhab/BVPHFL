#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

# --------------------------
# common params (override by env)
# --------------------------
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

OUT_ROOT="${OUT_ROOT:-results/nonsec_iot_4groups}"
TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${OUT_ROOT}/run_${TS}"
mkdir -p "${OUT_DIR}"

SEU_OUT_NAME="${SEU_OUT_NAME:-fed_seu_iot_4c}"
SEU_CSV_PATH="${SEU_CSV_PATH:-}"
SEU_SOURCE_URL="${SEU_SOURCE_URL:-}"
SEU_LABEL_COL="${SEU_LABEL_COL:-}"

CASAS_OUT_NAME="${CASAS_OUT_NAME:-fed_casas_prompting_4c}"
CASAS_LABEL_COL="${CASAS_LABEL_COL:-activityID}"

log(){ echo "[$(date '+%F %T')] $*"; }

run_baseline(){
  local dataset="$1"
  local tag="$2"
  local log_file="${OUT_DIR}/${tag}.log"
  log "baseline start: ${tag}"
  mpiexec -n "${N_CLIENTS}" python run_exp.py \
    --comm_backend file \
    --dataset "${dataset}" \
    --algorithm ProxyFL \
    --partition_type class \
    --n_clients "${N_CLIENTS}" \
    --n_client_data "${PER_CLIENT_TRAIN}" \
    --n_rounds "${N_ROUNDS}" \
    --n_epochs "${N_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --private_model_type "${PRIVATE_MODEL}" \
    --proxy_model_type "${PROXY_MODEL}" \
    --optimizer "${OPTIMIZER}" \
    --optimizer_type "${OPTIMIZER_TYPE}" \
    --lr "${LR}" \
    --dml_weight "${DML_WEIGHT}" \
    --major_percent "${MAJOR_PERCENT}" \
    --use_private_SGD 0 \
    --noise_multiplier 1.0 \
    --l2_norm_clip 1.0 \
    --seed "${SEED}" \
    --verbose 1 \
    > "${log_file}" 2>&1
  log "baseline done: ${tag} -> ${log_file}"
}

run_chain(){
  local dataset="$1"
  local tag="$2"
  local job_id="${tag}_${TS}"
  local log_file="${OUT_DIR}/${tag}.log"
  log "chain start: ${tag}"
  JOB_ID="${job_id}" \
  DATASET="${dataset}" \
  N_CLIENTS="${N_CLIENTS}" \
  N_ROUNDS="${N_ROUNDS}" \
  N_EPOCHS="${N_EPOCHS}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  N_CLIENT_DATA="${PER_CLIENT_TRAIN}" \
  PRIVATE_MODEL="${PRIVATE_MODEL}" \
  PROXY_MODEL="${PROXY_MODEL}" \
  OPTIMIZER="${OPTIMIZER}" \
  OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" \
  LR="${LR}" \
  DML_WEIGHT="${DML_WEIGHT}" \
  MAJOR_PERCENT="${MAJOR_PERCENT}" \
  CHAIN_USE_IPFS=0 \
  ENCRYPT_PAYLOADS=0 \
  CHAIN_REQUIRE_ZK_VERIFY=1 \
  REJECT_ROUND_ON_ERROR=1 \
  AGGREGATE_VERIFIED_ONLY=1 \
  DELEGATE_STRICT=1 \
  RUST_PROVE_VERIFY_EACH_ROUND=1 \
  RUST_VERIFY_EACH_ROUND=1 \
  RUST_POST_TRAIN_PROVE_VERIFY=0 \
  RUST_K=18 \
  RUST_K_MAX=18 \
  VERIFY_STRICT_VK_HASH=0 \
  ONCHAIN_WRITE_RESULT=0 \
  bash run_chain_agg_verify.sh > "${log_file}" 2>&1
  log "chain done: ${tag} -> ${log_file}"
}

# --------------------------
# prepare CASAS
# --------------------------
log "prepare CASAS dataset"
python scripts/federated_datasets/prepare_fed_casas_prompting.py \
  --out-name "${CASAS_OUT_NAME}" \
  --n-clients "${N_CLIENTS}" \
  --per-client-train "${PER_CLIENT_TRAIN}" \
  --label-col "${CASAS_LABEL_COL}" \
  --seed "${SEED}" \
  --clean

# --------------------------
# prepare SEU-IoT (requires local csv or url)
# --------------------------
log "prepare SEU-IoT dataset"
set +e
seu_cmd=(
  python scripts/federated_datasets/prepare_fed_seu_iot.py
  --out-name "${SEU_OUT_NAME}"
  --n-clients "${N_CLIENTS}"
  --per-client-train "${PER_CLIENT_TRAIN}"
  --seed "${SEED}"
  --clean
)
if [[ -n "${SEU_CSV_PATH}" ]]; then
  seu_cmd+=(--csv-path "${SEU_CSV_PATH}")
fi
if [[ -n "${SEU_SOURCE_URL}" ]]; then
  seu_cmd+=(--source-url "${SEU_SOURCE_URL}")
fi
if [[ -n "${SEU_LABEL_COL}" ]]; then
  seu_cmd+=(--label-col "${SEU_LABEL_COL}")
fi
"${seu_cmd[@]}"
SEU_RC=$?
set -e
if [[ ${SEU_RC} -ne 0 ]]; then
  cat <<EOF
[ERROR] SEU-IoT 数据准备失败。
请提供：
  - SEU_CSV_PATH=/abs/path/to/seu_iot.csv
或
  - SEU_SOURCE_URL=<可直链下载URL>
EOF
  exit 2
fi

# --------------------------
# 4 groups
# --------------------------
run_baseline "${SEU_OUT_NAME}"   "group1_seu_baseline"
run_chain    "${SEU_OUT_NAME}"   "group2_seu_chain"
run_baseline "${CASAS_OUT_NAME}" "group3_casas_baseline"
run_chain    "${CASAS_OUT_NAME}" "group4_casas_chain"

log "all 4 groups completed. logs in: ${OUT_DIR}"
