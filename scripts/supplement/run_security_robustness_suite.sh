#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# ------------------------------
# common config
# ------------------------------
DATASET="${DATASET:-fed_iot_activity_4c}"
N_CLIENTS="${N_CLIENTS:-4}"
N_ROUNDS="${N_ROUNDS:-30}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
N_CLIENT_DATA="${N_CLIENT_DATA:-800}"
SEED="${SEED:-0}"

PRIVATE_MODEL="${PRIVATE_MODEL:-cnn1}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"

MAL_CLIENTS="${MAL_CLIENTS:-[0,2]}"
CASES="${CASES:-clean,byzantine_signflip,backdoor,forged_submission}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/supplement_security/run_${TS}"
mkdir -p "${OUT_DIR}"
echo "${OUT_DIR}" > /tmp/supp_security_last_dir.txt

log(){ echo "[$(date '+%F %T')] $*"; }

run_case(){
  local case_name="$1"; shift
  local job_id="sec_${case_name}_${TS}"
  local log_file="${OUT_DIR}/${case_name}.log"
  log "case start: ${case_name}"
  set +e
  env JOB_ID="${job_id}" DATASET="${DATASET}" N_CLIENTS="${N_CLIENTS}" N_ROUNDS="${N_ROUNDS}" N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" N_CLIENT_DATA="${N_CLIENT_DATA}" PRIVATE_MODEL="${PRIVATE_MODEL}" PROXY_MODEL="${PROXY_MODEL}" \
    OPTIMIZER="${OPTIMIZER}" OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" LR="${LR}" DML_WEIGHT="${DML_WEIGHT}" MAJOR_PERCENT="${MAJOR_PERCENT}" \
    CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY=1 REJECT_ROUND_ON_ERROR=1 AGGREGATE_VERIFIED_ONLY=1 DELEGATE_STRICT=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 RUST_VERIFY_EACH_ROUND=1 RUST_POST_TRAIN_PROVE_VERIFY=0 RUST_K=18 RUST_K_MAX=18 VERIFY_STRICT_VK_HASH=0 \
    ONCHAIN_WRITE_RESULT=0 "$@" bash run_chain_agg_verify.sh > "${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${job_id},${case_name},${rc},${log_file}" >> "${OUT_DIR}/cases.csv"
  if [[ ${rc} -eq 0 ]]; then
    log "case done: ${case_name} (rc=0)"
  else
    log "case done: ${case_name} (rc=${rc}, expected for strict interception cases)"
  fi
}

# prerequisite dataset
if [[ ! -f "datasets/${DATASET}/manifest.json" ]]; then
  if [[ "${DATASET}" == "fed_iot_activity_4c" ]]; then
    python scripts/federated_datasets/prepare_fed_uci_har.py --out-name fed_iot_activity_4c --n-clients "${N_CLIENTS}" --seed "${SEED}" --clean
  else
    echo "[ERROR] missing dataset manifest: datasets/${DATASET}/manifest.json"
    exit 2
  fi
fi

: > "${OUT_DIR}/cases.csv"

if [[ ",${CASES}," == *",clean,"* ]]; then
  run_case clean \
    MALICIOUS_CLIENTS='[]' MALICIOUS_MODE=none MALICIOUS_STRENGTH=0 LABEL_FLIP_PROB=0 MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=0
fi

if [[ ",${CASES}," == *",byzantine_signflip,"* ]]; then
  run_case byzantine_signflip \
    MALICIOUS_CLIENTS="${MAL_CLIENTS}" MALICIOUS_MODE=sign_flip MALICIOUS_STRENGTH=1.0 LABEL_FLIP_PROB=0 MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=1.0
fi

if [[ ",${CASES}," == *",backdoor,"* ]]; then
  run_case backdoor \
    MALICIOUS_CLIENTS="${MAL_CLIENTS}" MALICIOUS_MODE=backdoor MALICIOUS_STRENGTH=0 LABEL_FLIP_PROB=1.0 MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=1.0 \
    BACKDOOR_TARGET=0 BACKDOOR_TRIGGER_SIZE=3 BACKDOOR_TRIGGER_VALUE=1.0 TRACK_BACKDOOR_ASR=1
fi

if [[ ",${CASES}," == *",forged_submission,"* ]]; then
  run_case forged_submission \
    MALICIOUS_CLIENTS="${MAL_CLIENTS}" MALICIOUS_MODE=forged_submission MALICIOUS_STRENGTH=0.05 LABEL_FLIP_PROB=0 MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=1.0
fi

# 5) Gradient inversion assessment on clean run (round 0, client 0)
CLEAN_JOB=$(awk -F',' '$2=="clean"{print $1}' "${OUT_DIR}/cases.csv" | tail -n 1)
if [[ -n "${CLEAN_JOB}" ]]; then
  python scripts/security_eval/gradient_inversion_dlg.py \
    --dataset "${DATASET}" --job-id "${CLEAN_JOB}" --client-id 0 --round-idx 0 \
    --proxy-model-type "${PROXY_MODEL}" --iters 200 --inv-lr 0.1 --device cpu \
    --out-dir "${OUT_DIR}/gradient_inversion"
fi

log "security suite completed: ${OUT_DIR}"
