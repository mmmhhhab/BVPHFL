#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/pamap2_article_suite_${TS}}"
mkdir -p "${OUT_DIR}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

# --------------------------------------------------
# Common article-aligned settings
# --------------------------------------------------
SEED="${SEED:-0}"
N_EPOCHS="${N_EPOCHS:-1}"
N_ROUNDS="${N_ROUNDS:-30}"
BATCH_SIZE="${BATCH_SIZE:-128}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-1}"
NOISE_MULTIPLIER="${NOISE_MULTIPLIER:-1.0}"
L2_NORM_CLIP="${L2_NORM_CLIP:-1.0}"
NUM_CLASSES=12

PAMAP2_8C_DATASET="${PAMAP2_8C_DATASET:-fed_pamap2_8c_paper_seed1}"
PAMAP2_4C_DATASET="${PAMAP2_4C_DATASET:-fed_pamap2_4c_paper_seed1}"

mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/meta" "${OUT_DIR}/manifests"

prepare_dataset() {
  local out_name="$1"
  local n_clients="$2"
  if [[ -f "datasets/${out_name}/manifest.json" ]]; then
    return 0
  fi
  log "prepare dataset: ${out_name} (clients=${n_clients})"
  python scripts/federated_datasets/prepare_fed_pamap2.py \
    --out-name "${out_name}" \
    --n-clients "${n_clients}" \
    --seed 1 \
    --clean | tee -a "${OUT_DIR}/driver.log"
}

run_file_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local private_model="$1"; shift
  local proxy_model="$1"; shift
  local result_dir="${OUT_DIR}/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"

  log "start file case: ${name}"
  mkdir -p "${result_dir}"
  set +e
  mpiexec \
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
      --n_client_data 4000 \
      --private_model_type "${private_model}" \
      --proxy_model_type "${proxy_model}" \
      --use_private_SGD "${USE_PRIVATE_SGD}" \
      --noise_multiplier "${NOISE_MULTIPLIER}" \
      --l2_norm_clip "${L2_NORM_CLIP}" \
      --optimizer "${OPTIMIZER}" \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --n_epochs "${N_EPOCHS}" \
      --n_rounds "${N_ROUNDS}" \
      --batch_size "${BATCH_SIZE}" \
      --verbose 1 \
      --malicious_clients '[]' \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --num_classes "${NUM_CLASSES}" \
      --malicious_rounds_mode ratio \
      --malicious_rounds_ratio 0.0 \
      --ce_weight_priv 0.4 \
      --kl_weight_priv 0.2 \
      --mse_weight_priv 0.4 \
      --ce_weight_proxy 0.0 \
      --kl_weight_proxy 1.0 \
      --mse_weight_proxy 0.0 \
      --temperature 2.0 \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},file,${dataset},${n_clients},${private_model},${proxy_model},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return "${rc}"
}

run_chain_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local private_model="$1"; shift
  local proxy_model="$1"; shift
  local rust_k="$1"; shift
  local root_k="$1"; shift
  local malicious_clients="${1:-[]}"
  local malicious_mode="${2:-none}"
  local malicious_strength="${3:-0.0}"

  local log_file="${OUT_DIR}/logs/${name}.log"
  local job_id="pamap2_${name}_${TS}"

  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    N_CLIENT_DATA=4000 \
    DATASET="${dataset}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${private_model}" \
    PROXY_MODEL="${proxy_model}" \
    OPTIMIZER="${OPTIMIZER}" \
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" \
    LR="${LR}" \
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD}" \
    NOISE_MULTIPLIER="${NOISE_MULTIPLIER}" \
    L2_NORM_CLIP="${L2_NORM_CLIP}" \
    MAJOR_PERCENT="${MAJOR_PERCENT}" \
    DML_WEIGHT="${DML_WEIGHT}" \
    SEED="${SEED}" \
    VERBOSE=1 \
    NUM_CLASSES="${NUM_CLASSES}" \
    MALICIOUS_CLIENTS="${malicious_clients}" \
    MALICIOUS_MODE="${malicious_mode}" \
    MALICIOUS_STRENGTH="${malicious_strength}" \
    LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all \
    MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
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
    VERIFY_STRICT_VK_HASH=0 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain,${dataset},${n_clients},${private_model},${proxy_model},${rust_k},${root_k},${malicious_clients},${malicious_mode},${malicious_strength},${rc},${job_id},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc})"
  return "${rc}"
}

run_attack_file_case() {
  local name="$1"; shift
  local malicious_clients="$1"; shift
  local malicious_mode="$1"; shift
  local malicious_strength="$1"; shift
  local result_dir="${OUT_DIR}/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"

  log "start attack file case: ${name}"
  mkdir -p "${result_dir}"
  set +e
  mpiexec \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n 4 python run_exp.py \
      --comm_backend file \
      --dataset "${PAMAP2_4C_DATASET}" \
      --algorithm ProxyFL \
      --seed "${SEED}" \
      --partition_type class \
      --n_clients 4 \
      --n_client_data 4000 \
      --private_model_type cnn1 \
      --proxy_model_type cnn1 \
      --use_private_SGD "${USE_PRIVATE_SGD}" \
      --noise_multiplier "${NOISE_MULTIPLIER}" \
      --l2_norm_clip "${L2_NORM_CLIP}" \
      --optimizer "${OPTIMIZER}" \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --n_epochs "${N_EPOCHS}" \
      --n_rounds "${N_ROUNDS}" \
      --batch_size "${BATCH_SIZE}" \
      --verbose 1 \
      --malicious_clients "${malicious_clients}" \
      --malicious_mode "${malicious_mode}" \
      --malicious_strength "${malicious_strength}" \
      --label_flip_prob 0.0 \
      --num_classes "${NUM_CLASSES}" \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 \
      --ce_weight_priv 0.4 \
      --kl_weight_priv 0.2 \
      --mse_weight_priv 0.4 \
      --ce_weight_proxy 0.0 \
      --kl_weight_proxy 1.0 \
      --mse_weight_proxy 0.0 \
      --temperature 2.0 \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},file,${malicious_clients},${malicious_mode},${malicious_strength},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/attack_file_cases.csv"
  log "done attack file case: ${name} (rc=${rc})"
  return "${rc}"
}

run_attack_chain_case() {
  local name="$1"; shift
  local malicious_clients="$1"; shift
  local malicious_strength="$1"; shift
  local log_file="${OUT_DIR}/logs/${name}.log"
  local job_id="pamap2_${name}_${TS}"

  log "start attack chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    N_CLIENTS=4 \
    N_ROUNDS="${N_ROUNDS}" \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    N_CLIENT_DATA=4000 \
    DATASET="${PAMAP2_4C_DATASET}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL=cnn1 \
    PROXY_MODEL=cnn1 \
    OPTIMIZER="${OPTIMIZER}" \
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" \
    LR="${LR}" \
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD}" \
    NOISE_MULTIPLIER="${NOISE_MULTIPLIER}" \
    L2_NORM_CLIP="${L2_NORM_CLIP}" \
    MAJOR_PERCENT="${MAJOR_PERCENT}" \
    DML_WEIGHT="${DML_WEIGHT}" \
    SEED="${SEED}" \
    VERBOSE=1 \
    NUM_CLASSES="${NUM_CLASSES}" \
    MALICIOUS_CLIENTS="${malicious_clients}" \
    MALICIOUS_MODE=forged_submission \
    MALICIOUS_STRENGTH="${malicious_strength}" \
    LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all \
    MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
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
    VERIFY_STRICT_VK_HASH=0 \
    CHAIN_VERIFY_ROOT_ONCHAIN=0 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=0 \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain,${malicious_clients},forged_submission,${malicious_strength},${rc},${job_id},${log_file}" >> "${OUT_DIR}/manifests/attack_chain_cases.csv"
  log "done attack chain case: ${name} (rc=${rc})"
  return "${rc}"
}

main() {
  : > "${OUT_DIR}/manifests/file_cases.csv"
  : > "${OUT_DIR}/manifests/chain_cases.csv"
  : > "${OUT_DIR}/manifests/attack_file_cases.csv"
  : > "${OUT_DIR}/manifests/attack_chain_cases.csv"

  # PAMAP2 only has 9 subjects. 4c and 8c are the faithful scalable settings without
  # reusing / fragmenting subjects into pseudo-clients.
  prepare_dataset "${PAMAP2_8C_DATASET}" 8
  prepare_dataset "${PAMAP2_4C_DATASET}" 4

  # 1) Model heterogeneity (article-style three scenarios)
  run_file_case hetero_s1_file_dp_8c30r "${PAMAP2_8C_DATASET}" 8 cnn1 cnn1 || true
  run_file_case hetero_s2_file_dp_8c30r "${PAMAP2_8C_DATASET}" 8 mlp cnn1 || true
  run_file_case hetero_s3_file_dp_8c30r "${PAMAP2_8C_DATASET}" 8 mlp ImprovedTinyResNet || true

  run_chain_case hetero_s1_chain_dp_8c1r "${PAMAP2_8C_DATASET}" 8 cnn1 cnn1 18 17 "[]" none 0.0 || true
  run_chain_case hetero_s2_chain_dp_8c1r "${PAMAP2_8C_DATASET}" 8 mlp cnn1 18 17 "[]" none 0.0 || true
  run_chain_case hetero_s3_chain_dp_8c1r "${PAMAP2_8C_DATASET}" 8 mlp ImprovedTinyResNet 20 17 "[]" none 0.0 || true

  # 2) Scalability on PAMAP2 (4c / 8c; 16c unsupported under subject-faithful split)
  run_file_case scale_4c_file_dp_30r "${PAMAP2_4C_DATASET}" 4 cnn1 cnn1 || true
  run_file_case scale_8c_file_dp_30r "${PAMAP2_8C_DATASET}" 8 cnn1 cnn1 || true
  run_chain_case scale_4c_chain_dp_1r "${PAMAP2_4C_DATASET}" 4 cnn1 cnn1 18 17 "[]" none 0.0 || true
  run_chain_case scale_8c_chain_dp_1r "${PAMAP2_8C_DATASET}" 8 cnn1 cnn1 18 17 "[]" none 0.0 || true

  # 3) Forged-update attack (no verification baseline vs proof-based rejection)
  run_attack_file_case attack_clean_file_dp_4c30r "[]" none 0.0 || true
  run_attack_file_case attack_forged_nogate_r25_file_dp_4c30r "[0]" forged_submission 0.5 || true
  run_attack_file_case attack_forged_nogate_r50_file_dp_4c30r "[0,1]" forged_submission 0.5 || true
  run_attack_file_case attack_forged_nogate_r75_file_dp_4c30r "[0,1,2]" forged_submission 0.5 || true

  run_attack_chain_case attack_forged_gate_r25_chain_dp_4c30r "[0]" 0.5 || true
  run_attack_chain_case attack_forged_gate_r50_chain_dp_4c30r "[0,1]" 0.5 || true
  run_attack_chain_case attack_forged_gate_r75_chain_dp_4c30r "[0,1,2]" 0.5 || true

  log "suite completed: ${OUT_DIR}"
}

main "$@"
