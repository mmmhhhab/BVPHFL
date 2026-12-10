#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

HETERO_PID_FILE="${HETERO_PID_FILE:-/tmp/maternal_health_hetero_last_pid.txt}"
HETERO_LOG_FILE="${HETERO_LOG_FILE:-/tmp/maternal_health_hetero_last_log.txt}"
BASE_SUITE_DIR="${BASE_SUITE_DIR:-results/maternal_health_remaining_20260518_205520}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/maternal_health_scale3250_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/summary"

MPI_BASE=(mpiexec --oversubscribe --mca pml ob1 --mca btl self,vader --mca btl_vader_single_copy_mechanism none --mca oob_tcp_if_include lo --mca btl_tcp_if_include lo)

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

wait_for_hetero() {
  local pid=""
  local logf=""
  [[ -f "${HETERO_PID_FILE}" ]] && pid="$(cat "${HETERO_PID_FILE}" 2>/dev/null || true)"
  [[ -f "${HETERO_LOG_FILE}" ]] && logf="$(cat "${HETERO_LOG_FILE}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]]; then
    log "waiting heterogeneity pid=${pid}"
    while ps -p "${pid}" >/dev/null 2>&1; do
      sleep 10
    done
  fi
  if [[ -n "${logf}" && -f "${logf}" ]]; then
    log "heterogeneity log completed tail:"
    tail -n 20 "${logf}" | tee -a "${OUT_DIR}/driver.log"
  fi
}

prepare_ds() {
  local out_name="$1"
  local n_clients="$2"
  if [[ -f "datasets/${out_name}/manifest.json" ]]; then
    log "dataset ready: ${out_name}"
    return 0
  fi
  log "prepare dataset: ${out_name} (${n_clients} clients)"
  python scripts/federated_datasets/prepare_fed_maternal_health.py --out-name "${out_name}" --n-clients "${n_clients}" --seed 0 --clean \
    | tee -a "${OUT_DIR}/driver.log"
}

run_file_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local result_dir="${OUT_DIR}/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  mkdir -p "${result_dir}"
  rm -f metrics/summary_seed_0_client_0.csv metrics/round_metrics_seed_0_client_0.csv metrics/comm_metrics_seed_0_client_0.csv || true
  log "start file case: ${name}"
  set +e
  "${MPI_BASE[@]}" -n "${n_clients}" python run_exp.py \
    --comm_backend file \
    --dataset "${dataset}" \
    --algorithm ProxyFL \
    --partition_type class \
    --private_model_type HeartMLP \
    --proxy_model_type HeartMLP \
    --optimizer adam \
    --optimizer_type adam \
    --lr 0.001 \
    --dml_weight 0.2 \
    --major_percent 0.3 \
    --use_private_SGD 0 \
    --noise_multiplier 0.0 \
    --l2_norm_clip 1.0 \
    --n_clients "${n_clients}" \
    --n_rounds 30 \
    --n_epochs 1 \
    --batch_size 32 \
    --seed 0 \
    --verbose 1 \
    --result_path "${result_dir}" > "${log_file}" 2>&1
  local rc=$?
  set -e
  cp -f metrics/summary_seed_0_client_0.csv "${result_dir}/summary.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_0_client_0.csv "${result_dir}/round.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_0_client_0.csv "${result_dir}/comm.csv" 2>/dev/null || true
  echo "${name},file,${dataset},${n_clients},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/summary/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

run_chain_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local job_id="maternal_${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
    N_EPOCHS=1 \
    BATCH_SIZE=32 \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL=HeartMLP \
    PROXY_MODEL=HeartMLP \
    OPTIMIZER=sgd \
    OPTIMIZER_TYPE=sgd \
    LR=0.05 \
    USE_PRIVATE_SGD=0 \
    NOISE_MULTIPLIER=0.0 \
    L2_NORM_CLIP=1.0 \
    DML_WEIGHT=0.2 \
    MAJOR_PERCENT=0.3 \
    SEED=0 \
    VERBOSE=1 \
    NUM_CLASSES=3 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS=1 \
    CHAIN_REQUIRE_SIGNATURE=0 \
    DELEGATE_REQUIRE_SIGNATURE=0 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=1 \
    DELEGATE_VERIFY_PROOF=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_PROOF_TYPE=training \
    RUST_K=18 \
    RUST_K_MAX=18 \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_K=17 \
    RUST_ROUND_ROOT_K_MAX=22 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_GRADIENT_TIMEOUT=1800 \
    bash run_chain_agg_verify.sh > "${log_file}" 2>&1
  local rc=$?
  set -e
  if [[ ${rc} -eq 0 ]]; then
    python scripts/supplement/export_nonrecursive_onchain_metrics.py --job-id "${job_id}" --project-root . > "${OUT_DIR}/logs/${name}_nonrec_export.log" 2>&1 || true
  fi
  echo "${name},chain,${dataset},${n_clients},${rc},${job_id},${log_file}" >> "${OUT_DIR}/summary/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  return ${rc}
}

: > "${OUT_DIR}/summary/file_cases.csv"
: > "${OUT_DIR}/summary/chain_cases.csv"
echo "name,mode,dataset,n_clients,rc,result_dir,log_file" >> "${OUT_DIR}/summary/file_cases.csv"
echo "name,mode,dataset,n_clients,rc,job_id,log_file" >> "${OUT_DIR}/summary/chain_cases.csv"

wait_for_hetero
prepare_ds fed_maternal_health_32c 32
prepare_ds fed_maternal_health_50c 50

run_file_case scale_clean_file_nodp_32c30r fed_maternal_health_32c 32 || true
run_file_case scale_clean_file_nodp_50c30r fed_maternal_health_50c 50 || true
run_chain_case scale_clean_chain_nodp_32c1r fed_maternal_health_32c 32 || true
run_chain_case scale_clean_chain_nodp_50c1r fed_maternal_health_50c 50 || true

python scripts/supplement/summarize_maternal_scalability_all.py \
  --base-suite-dir "${BASE_SUITE_DIR}" \
  --extra-suite-dir "${OUT_DIR}" \
  --out-md "${OUT_DIR}/summary/maternal_health_scalability_4_8_16_32_50_$(date +%Y%m%d).md" \
  > "${OUT_DIR}/logs/summarize_scalability.log" 2>&1 || true

log "scale 32/50 suite completed: ${OUT_DIR}"
