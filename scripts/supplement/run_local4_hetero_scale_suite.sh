#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/local4_hetero_scale_suite_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests"
echo "${OUT_DIR}" > /tmp/local4_hetero_scale_last_dir.txt

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

MPI_BASE=(mpiexec --oversubscribe --mca pml ob1 --mca btl self,vader --mca btl_vader_single_copy_mechanism none --mca oob_tcp_if_include lo --mca btl_tcp_if_include lo)

SEED="${SEED:-0}"
N_ROUNDS="${N_ROUNDS:-30}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
LR="${LR:-0.01}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-1}"
NOISE_MULTIPLIER="${NOISE_MULTIPLIER:-1.0}"
L2_NORM_CLIP="${L2_NORM_CLIP:-1.0}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
CHAIN_GRADIENT_TIMEOUT="${CHAIN_GRADIENT_TIMEOUT:-1800}"

: > "${OUT_DIR}/manifests/file_cases.csv"
: > "${OUT_DIR}/manifests/chain_cases.csv"
echo "name,dataset,n_clients,private_model,proxy_model,rc,result_dir,log_file" >> "${OUT_DIR}/manifests/file_cases.csv"
echo "name,dataset,n_clients,private_model,proxy_model,rc,job_id,log_file" >> "${OUT_DIR}/manifests/chain_cases.csv"

run_file_case() {
  local name="$1" dataset="$2" n_clients="$3" priv="$4" proxy="$5"
  local result_dir="${OUT_DIR}/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  mkdir -p "${result_dir}"
  log "start file case: ${name}"
  set +e
  "${MPI_BASE[@]}" -n "${n_clients}" python run_exp.py \
    --comm_backend file \
    --dataset "${dataset}" \
    --algorithm ProxyFL \
    --partition_type class \
    --private_model_type "${priv}" \
    --proxy_model_type "${proxy}" \
    --optimizer "${OPTIMIZER}" \
    --optimizer_type "${OPTIMIZER_TYPE}" \
    --lr "${LR}" \
    --dml_weight "${DML_WEIGHT}" \
    --major_percent "${MAJOR_PERCENT}" \
    --use_private_SGD "${USE_PRIVATE_SGD}" \
    --noise_multiplier "${NOISE_MULTIPLIER}" \
    --l2_norm_clip "${L2_NORM_CLIP}" \
    --n_clients "${n_clients}" \
    --n_rounds "${N_ROUNDS}" \
    --n_epochs "${N_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --seed "${SEED}" \
    --verbose 1 \
    --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},${dataset},${n_clients},${priv},${proxy},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

run_chain_case() {
  local name="$1" dataset="$2" n_clients="$3" priv="$4" proxy="$5" rust_k="$6" root_k="$7"
  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${priv}" \
    PROXY_MODEL="${proxy}" \
    OPTIMIZER="${OPTIMIZER}" \
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" \
    LR="${LR}" \
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD}" \
    NOISE_MULTIPLIER="${NOISE_MULTIPLIER}" \
    L2_NORM_CLIP="${L2_NORM_CLIP}" \
    DML_WEIGHT="${DML_WEIGHT}" \
    MAJOR_PERCENT="${MAJOR_PERCENT}" \
    SEED="${SEED}" \
    VERBOSE=1 \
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
    RUST_K="${rust_k}" \
    RUST_K_MAX="${rust_k}" \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_K="${root_k}" \
    RUST_ROUND_ROOT_K_MAX=22 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_GRADIENT_TIMEOUT="${CHAIN_GRADIENT_TIMEOUT}" \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  if [[ ${rc} -eq 0 ]]; then
    python scripts/supplement/export_nonrecursive_onchain_metrics.py --job-id "${job_id}" --project-root . > "${OUT_DIR}/logs/${name}_nonrec_export.log" 2>&1 || true
  fi
  echo "${name},${dataset},${n_clients},${priv},${proxy},${rc},${job_id},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  return ${rc}
}

prepare_scale_dataset() {
  local key="$1" n_clients="$2" out_name="$3"
  if [[ -f "datasets/${out_name}/manifest.json" ]]; then
    log "dataset ready: ${out_name}"
    return 0
  fi
  log "prepare dataset: ${out_name}"
  case "${key}" in
    ninfea)
      python scripts/federated_datasets/prepare_fed_ninfea.py --out-name "${out_name}" --n-clients "${n_clients}" --seed "${SEED}" | tee -a "${OUT_DIR}/driver.log"
      ;;
    ctu)
      python scripts/federated_datasets/prepare_fed_ctu_uhb_ctg.py --out-name "${out_name}" --n-clients "${n_clients}" --seed "${SEED}" | tee -a "${OUT_DIR}/driver.log"
      ;;
    ppg)
      python scripts/federated_datasets/prepare_fed_ppg_dalia.py --out-name "${out_name}" --n-clients "${n_clients}" --seed "${SEED}" --female-only | tee -a "${OUT_DIR}/driver.log"
      ;;
    wesad)
      python scripts/federated_datasets/prepare_fed_wesad.py --out-name "${out_name}" --n-clients "${n_clients}" --seed "${SEED}" --female-only | tee -a "${OUT_DIR}/driver.log"
      ;;
    *)
      echo "unknown dataset key: ${key}" >&2
      return 1
      ;;
  esac
}

# 3) 异构模型实验（30r file + 1r chain）
DATASETS=(
  "fed_ninfea_8c|8|ninfea"
  "fed_ctu_uhb_ctg_8c|8|ctu"
  "fed_wesad_female_3c|3|wesad"
  "fed_ppg_dalia_female_8c|8|ppg"
)
SCENARIOS=(
  "s1|cnn1|cnn1|18|17"
  "s2|mlp|cnn1|18|17"
  "s3|cnn1|mlp|18|17"
)
for ds_spec in "${DATASETS[@]}"; do
  IFS='|' read -r ds nc ds_key <<<"${ds_spec}"
  for sc_spec in "${SCENARIOS[@]}"; do
    IFS='|' read -r sc priv proxy rk rrk <<<"${sc_spec}"
    run_file_case "hetero_${sc}_file_${ds}" "${ds}" "${nc}" "${priv}" "${proxy}" || true
    run_chain_case "hetero_${sc}_chain_${ds}" "${ds}" "${nc}" "${priv}" "${proxy}" "${rk}" "${rrk}" || true
  done
  log "hetero done for ${ds}"
done

# 4) 可扩展性实验（仅对“自然客户端数足够”的数据集做）
# - NInFEA: 4 / 8 / 16
# - CTU-UHB CTG: 4 / 8 / 16
# - PPG-DaLiA female-only: 4 / 8
# - WESAD female-only: 仅 3 位女性 subject，不做 4/8/16 扩展
SCALE_SPECS=(
  "ninfea|4|fed_ninfea_4c|18|17"
  "ninfea|8|fed_ninfea_8c|18|17"
  "ninfea|16|fed_ninfea_16c|18|17"
  "ctu|4|fed_ctu_uhb_ctg_4c|18|17"
  "ctu|8|fed_ctu_uhb_ctg_8c|18|17"
  "ctu|16|fed_ctu_uhb_ctg_16c|18|17"
  "ppg|4|fed_ppg_dalia_female_4c|18|17"
  "ppg|8|fed_ppg_dalia_female_8c|18|17"
)
for spec in "${SCALE_SPECS[@]}"; do
  IFS='|' read -r key nc out_name rk rrk <<<"${spec}"
  prepare_scale_dataset "${key}" "${nc}" "${out_name}"
  run_file_case "scale_${out_name}_file" "${out_name}" "${nc}" cnn1 cnn1 || true
  run_chain_case "scale_${out_name}_chain" "${out_name}" "${nc}" cnn1 cnn1 "${rk}" "${rrk}" || true
done

log "suite completed: ${OUT_DIR}"
