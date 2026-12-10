#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/maternal_health_remaining_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/attack" "${OUT_DIR}/scale" "${OUT_DIR}/hetero" "${OUT_DIR}/summary"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

MPI_BASE=(mpiexec --oversubscribe --mca pml ob1 --mca btl self,vader --mca btl_vader_single_copy_mechanism none --mca oob_tcp_if_include lo --mca btl_tcp_if_include lo)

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
  local priv="$1"; shift
  local proxy="$1"; shift
  local optimizer="$1"; shift
  local lr="$1"; shift
  local dml="$1"; shift
  local batch="$1"; shift
  local dp_flag="$1"; shift
  local noise="$1"; shift
  local rounds="$1"; shift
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
    --private_model_type "${priv}" \
    --proxy_model_type "${proxy}" \
    --optimizer "${optimizer}" \
    --optimizer_type "${optimizer}" \
    --lr "${lr}" \
    --dml_weight "${dml}" \
    --major_percent 0.3 \
    --use_private_SGD "${dp_flag}" \
    --noise_multiplier "${noise}" \
    --l2_norm_clip 1.0 \
    --n_clients "${n_clients}" \
    --n_rounds "${rounds}" \
    --n_epochs 1 \
    --batch_size "${batch}" \
    --seed 0 \
    --verbose 1 \
    --result_path "${result_dir}" > "${log_file}" 2>&1
  local rc=$?
  set -e
  cp -f metrics/summary_seed_0_client_0.csv "${result_dir}/summary.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_0_client_0.csv "${result_dir}/round.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_0_client_0.csv "${result_dir}/comm.csv" 2>/dev/null || true
  echo "${name},file,${dataset},${n_clients},${priv},${proxy},${optimizer},${lr},${dml},${batch},${dp_flag},${noise},${rounds},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/summary/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

run_chain_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local priv="$1"; shift
  local proxy="$1"; shift
  local optimizer="$1"; shift
  local lr="$1"; shift
  local dml="$1"; shift
  local batch="$1"; shift
  local dp_flag="$1"; shift
  local noise="$1"; shift
  local rounds="$1"; shift
  local root_onchain="$1"; shift
  local job_id="maternal_${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS="${rounds}" \
    N_EPOCHS=1 \
    BATCH_SIZE="${batch}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${priv}" \
    PROXY_MODEL="${proxy}" \
    OPTIMIZER="${optimizer}" \
    OPTIMIZER_TYPE="${optimizer}" \
    LR="${lr}" \
    USE_PRIVATE_SGD="${dp_flag}" \
    NOISE_MULTIPLIER="${noise}" \
    L2_NORM_CLIP=1.0 \
    DML_WEIGHT="${dml}" \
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
    CHAIN_VERIFY_ROOT_ONCHAIN="${root_onchain}" \
    CHAIN_REQUIRE_ROOT_ONCHAIN="${root_onchain}" \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_GRADIENT_TIMEOUT=1800 \
    bash run_chain_agg_verify.sh > "${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain,${dataset},${n_clients},${priv},${proxy},${optimizer},${lr},${dml},${batch},${dp_flag},${noise},${rounds},${root_onchain},${rc},${job_id},${log_file}" >> "${OUT_DIR}/summary/chain_cases.csv"
  if [[ ${rc} -eq 0 && "${root_onchain}" == "1" ]]; then
    python scripts/supplement/export_nonrecursive_onchain_metrics.py --job-id "${job_id}" --project-root . > "${OUT_DIR}/logs/${name}_nonrec_export.log" 2>&1 || true
  fi
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  return ${rc}
}

: > "${OUT_DIR}/summary/file_cases.csv"
: > "${OUT_DIR}/summary/chain_cases.csv"
echo "name,mode,dataset,n_clients,private_model,proxy_model,optimizer,lr,dml_weight,batch_size,dp_flag,noise,n_rounds,rc,result_dir,log_file" >> "${OUT_DIR}/summary/file_cases.csv"
echo "name,mode,dataset,n_clients,private_model,proxy_model,optimizer,lr,dml_weight,batch_size,dp_flag,noise,n_rounds,root_onchain,rc,job_id,log_file" >> "${OUT_DIR}/summary/chain_cases.csv"

prepare_ds fed_maternal_health_4c 4
prepare_ds fed_maternal_health_8c 8
prepare_ds fed_maternal_health_16c 16

log "=== attack sweeps (30 rounds, forged_submission, on-chain gated vs ungated) ==="
env OUT_DIR="${OUT_DIR}/attack/r25" \
  DATASET="fed_maternal_health_4c" \
  N_CLIENTS=4 \
  N_ROUNDS=30 \
  N_EPOCHS=1 \
  BATCH_SIZE=32 \
  PRIVATE_MODEL=HeartMLP \
  PROXY_MODEL=HeartMLP \
  OPTIMIZER=sgd \
  OPTIMIZER_TYPE=sgd \
  LR=0.05 \
  DML_WEIGHT=0.2 \
  MAJOR_PERCENT=0.3 \
  USE_PRIVATE_SGD=0 \
  ATTACK_MODE=forged_submission \
  ATTACK_STRENGTH=0.5 \
  ATTACK_RATIOS=25 \
  bash scripts/supplement/run_chain_gated_vs_ungated_accuracy.sh | tee -a "${OUT_DIR}/driver.log"

env OUT_DIR="${OUT_DIR}/attack/r50" \
  DATASET="fed_maternal_health_4c" \
  N_CLIENTS=4 \
  N_ROUNDS=30 \
  N_EPOCHS=1 \
  BATCH_SIZE=32 \
  PRIVATE_MODEL=HeartMLP \
  PROXY_MODEL=HeartMLP \
  OPTIMIZER=sgd \
  OPTIMIZER_TYPE=sgd \
  LR=0.05 \
  DML_WEIGHT=0.2 \
  MAJOR_PERCENT=0.3 \
  USE_PRIVATE_SGD=0 \
  ATTACK_MODE=forged_submission \
  ATTACK_STRENGTH=0.5 \
  ATTACK_RATIOS=50 \
  bash scripts/supplement/run_chain_gated_vs_ungated_accuracy.sh | tee -a "${OUT_DIR}/driver.log"

log "=== scalability (clean 30r + chain 1r) ==="
run_file_case scale_clean_file_nodp_4c30r fed_maternal_health_4c 4 HeartMLP HeartMLP adam 0.001 0.2 32 0 0.0 30 || true
run_file_case scale_clean_file_nodp_8c30r fed_maternal_health_8c 8 HeartMLP HeartMLP adam 0.001 0.2 32 0 0.0 30 || true
run_file_case scale_clean_file_nodp_16c30r fed_maternal_health_16c 16 HeartMLP HeartMLP adam 0.001 0.2 32 0 0.0 30 || true
run_chain_case scale_clean_chain_nodp_4c1r fed_maternal_health_4c 4 HeartMLP HeartMLP sgd 0.05 0.2 32 0 0.0 1 1 || true
run_chain_case scale_clean_chain_nodp_8c1r fed_maternal_health_8c 8 HeartMLP HeartMLP sgd 0.05 0.2 32 0 0.0 1 1 || true
run_chain_case scale_clean_chain_nodp_16c1r fed_maternal_health_16c 16 HeartMLP HeartMLP sgd 0.05 0.2 32 0 0.0 1 1 || true

log "=== heterogeneity (4c, clean 30r + chain 1r) ==="
run_file_case hetero_s1_file_4c30r fed_maternal_health_4c 4 HeartMLP HeartMLP adam 0.001 0.2 32 0 0.0 30 || true
run_file_case hetero_s2_file_4c30r fed_maternal_health_4c 4 HeartMLPWide HeartMLP adam 0.001 0.2 32 0 0.0 30 || true
run_file_case hetero_s3_file_4c30r fed_maternal_health_4c 4 HeartMLP HeartMLPWide adam 0.001 0.2 32 0 0.0 30 || true
run_chain_case hetero_s1_chain_4c1r fed_maternal_health_4c 4 HeartMLP HeartMLP sgd 0.05 0.2 32 0 0.0 1 1 || true
run_chain_case hetero_s2_chain_4c1r fed_maternal_health_4c 4 HeartMLPWide HeartMLP sgd 0.05 0.2 32 0 0.0 1 1 || true
run_chain_case hetero_s3_chain_4c1r fed_maternal_health_4c 4 HeartMLP HeartMLPWide sgd 0.05 0.2 32 0 0.0 1 1 || true

log "suite completed: ${OUT_DIR}"
