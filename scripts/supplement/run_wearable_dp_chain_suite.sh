#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
SUITE_DATASET="${SUITE_DATASET:-pamap2}"   # pamap2 | wisdm507
STAGE="${STAGE:-all}"                      # all | prepare | utility | chain | attack | attack_file | scale
OUT_DIR="${OUT_DIR:-results/wearable_${SUITE_DATASET}_suite_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests" "${OUT_DIR}/privacy"
echo "${OUT_DIR}" > /tmp/wearable_${SUITE_DATASET}_suite_last_dir.txt

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

case "${SUITE_DATASET}" in
  pamap2)
    DATASET_8C="${DATASET_8C:-fed_pamap2_8c_paper_seed1}"
    DATASET_4C="${DATASET_4C:-fed_pamap2_4c_paper_seed1}"
    PREPARE_CMD_8C=(python scripts/federated_datasets/prepare_fed_pamap2.py --out-name "${DATASET_8C}" --n-clients 8 --seed 1 --clean)
    PREPARE_CMD_4C=(python scripts/federated_datasets/prepare_fed_pamap2.py --out-name "${DATASET_4C}" --n-clients 4 --seed 1 --clean)
    NUM_CLASSES="${NUM_CLASSES:-12}"
    N_CLIENT_DATA="${N_CLIENT_DATA:-4000}"
    N_EPOCHS="${N_EPOCHS:-1}"
    BATCH_SIZE="${BATCH_SIZE:-128}"
    LR="${LR:-0.01}"
    OPTIMIZER="${OPTIMIZER:-sgd}"
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
    PRIVATE_MODEL="${PRIVATE_MODEL:-mlp}"
    PROXY_MODEL="${PROXY_MODEL:-cnn1}"
    PRIVATE_MODEL_ATTACK="${PRIVATE_MODEL_ATTACK:-cnn1}"
    PROXY_MODEL_ATTACK="${PROXY_MODEL_ATTACK:-cnn1}"
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-1}"
    NOISE_MULTIPLIER="${NOISE_MULTIPLIER:-1.0}"
    L2_NORM_CLIP="${L2_NORM_CLIP:-1.0}"
    DML_WEIGHT="${DML_WEIGHT:-0.2}"
    MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
    CE_WEIGHT_PRIV="${CE_WEIGHT_PRIV:-0.4}"
    KL_WEIGHT_PRIV="${KL_WEIGHT_PRIV:-0.2}"
    MSE_WEIGHT_PRIV="${MSE_WEIGHT_PRIV:-0.4}"
    CE_WEIGHT_PROXY="${CE_WEIGHT_PROXY:-0.0}"
    KL_WEIGHT_PROXY="${KL_WEIGHT_PROXY:-1.0}"
    MSE_WEIGHT_PROXY="${MSE_WEIGHT_PROXY:-0.0}"
    TEMPERATURE="${TEMPERATURE:-2.0}"
    RUST_K="${RUST_K:-18}"
    RUST_ROOT_K="${RUST_ROOT_K:-17}"
    ;;
  wisdm507)
    DATASET_8C="${DATASET_8C:-fed_wisdm_watch_8c_paper}"
    DATASET_4C="${DATASET_4C:-fed_wisdm_watch_4c_paper}"
    PREPARE_CMD_8C=(python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name "${DATASET_8C}" --n-clients 8 --seed 0 --clean)
    PREPARE_CMD_4C=(python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name "${DATASET_4C}" --n-clients 4 --seed 0 --clean)
    NUM_CLASSES="${NUM_CLASSES:-18}"
    N_CLIENT_DATA="${N_CLIENT_DATA:-4244}"
    N_EPOCHS="${N_EPOCHS:-2}"
    BATCH_SIZE="${BATCH_SIZE:-128}"
    LR="${LR:-0.01}"
    OPTIMIZER="${OPTIMIZER:-sgd}"
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
    PRIVATE_MODEL="${PRIVATE_MODEL:-cnn1}"
    PROXY_MODEL="${PROXY_MODEL:-cnn1}"
    PRIVATE_MODEL_ATTACK="${PRIVATE_MODEL_ATTACK:-cnn1}"
    PROXY_MODEL_ATTACK="${PROXY_MODEL_ATTACK:-cnn1}"
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-1}"
    NOISE_MULTIPLIER="${NOISE_MULTIPLIER:-0.5}"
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
    RUST_K="${RUST_K:-18}"
    RUST_ROOT_K="${RUST_ROOT_K:-17}"
    ;;
  *)
    echo "[ERROR] unsupported SUITE_DATASET=${SUITE_DATASET}" >&2
    exit 2
    ;;
esac

SEED="${SEED:-0}"
N_ROUNDS="${N_ROUNDS:-30}"
ATTACK_RATIO="${ATTACK_RATIO:-25}"
ATTACK_MODE="${ATTACK_MODE:-forged_submission}"
ATTACK_STRENGTH="${ATTACK_STRENGTH:-0.5}"
ATTACK_FILE_GRADIENT_AGGREGATION="${ATTACK_FILE_GRADIENT_AGGREGATION:-1}"
ATTACK_GATE_REJECT_ROUND_ON_ERROR="${ATTACK_GATE_REJECT_ROUND_ON_ERROR:-0}"
ATTACK_GATE_DELEGATE_STRICT="${ATTACK_GATE_DELEGATE_STRICT:-0}"
ATTACK_GATE_AGGREGATE_VERIFIED_ONLY="${ATTACK_GATE_AGGREGATE_VERIFIED_ONLY:-1}"
ATTACK_GATE_MIN_VERIFIED_CLIENTS="${ATTACK_GATE_MIN_VERIFIED_CLIENTS:-3}"

ratio_to_clients() {
  local ratio="$1"
  case "$ratio" in
    25) printf '[0]' ;;
    50) printf '[0,1]' ;;
    75) printf '[0,1,2]' ;;
    100) printf '[0,1,2,3]' ;;
    *) printf '[]' ;;
  esac
}

prepare_if_missing(){
  local ds="$1"; shift
  if [[ -f "datasets/${ds}/manifest.json" ]]; then
    log "dataset ready: ${ds}"
    return 0
  fi
  log "prepare dataset: ${ds}"
  "$@" | tee -a "${OUT_DIR}/driver.log"
}

run_file_case(){
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local priv="$1"; shift
  local proxy="$1"; shift
  local dp_flag="$1"; shift
  local noise="$1"; shift
  local n_rounds="$1"; shift
  local n_epochs="$1"; shift
  local file_grad_agg="${1:-0}"; shift || true
  local malicious_clients="${1:-[]}"; shift || true
  local malicious_mode="${1:-none}"; shift || true
  local malicious_strength="${1:-0.0}"; shift || true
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
      --private_model_type "${priv}" \
      --proxy_model_type "${proxy}" \
      --use_private_SGD "${dp_flag}" \
      --noise_multiplier "${noise}" \
      --l2_norm_clip "${L2_NORM_CLIP}" \
      --optimizer "${OPTIMIZER}" \
      --optimizer_type "${OPTIMIZER_TYPE}" \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --n_epochs "${n_epochs}" \
      --n_rounds "${n_rounds}" \
      --batch_size "${BATCH_SIZE}" \
      --verbose 1 \
      --file_gradient_aggregation "${file_grad_agg}" \
      --malicious_clients "${malicious_clients}" \
      --malicious_mode "${malicious_mode}" \
      --malicious_strength "${malicious_strength}" \
      --label_flip_prob 0.0 \
      --num_classes "${NUM_CLASSES}" \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 \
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
  echo "${name},file,${dataset},${n_clients},${priv},${proxy},${dp_flag},${noise},${n_rounds},${n_epochs},${file_grad_agg},${malicious_clients},${malicious_mode},${malicious_strength},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

run_chain_case(){
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local priv="$1"; shift
  local proxy="$1"; shift
  local dp_flag="$1"; shift
  local noise="$1"; shift
  local n_rounds="$1"; shift
  local malicious_clients="${1:-[]}"; shift || true
  local malicious_mode="${1:-none}"; shift || true
  local malicious_strength="${1:-0.0}"; shift || true
  local root_onchain="${1:-1}"; shift || true
  local reject_round_on_error="${1:-1}"; shift || true
  local delegate_strict="${1:-1}"; shift || true
  local aggregate_verified_only="${1:-1}"; shift || true
  local min_verified_clients="${1:-1}"; shift || true
  local job_id="${SUITE_DATASET}_${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS="${n_rounds}" \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    N_CLIENT_DATA="${N_CLIENT_DATA}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${priv}" \
    PROXY_MODEL="${proxy}" \
    OPTIMIZER="${OPTIMIZER}" \
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" \
    LR="${LR}" \
    USE_PRIVATE_SGD="${dp_flag}" \
    NOISE_MULTIPLIER="${noise}" \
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
    MALICIOUS_CLIENTS="${malicious_clients}" \
    MALICIOUS_MODE="${malicious_mode}" \
    MALICIOUS_STRENGTH="${malicious_strength}" \
    LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all \
    MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR="${reject_round_on_error}" \
    AGGREGATE_VERIFIED_ONLY="${aggregate_verified_only}" \
    CHAIN_MIN_VERIFIED_CLIENTS="${min_verified_clients}" \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT="${delegate_strict}" \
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
    CHAIN_VERIFY_ROOT_ONCHAIN="${root_onchain}" \
    CHAIN_REQUIRE_ROOT_ONCHAIN="${root_onchain}" \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_TIMEOUT=1800 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},chain,${dataset},${n_clients},${priv},${proxy},${dp_flag},${noise},${n_rounds},${malicious_clients},${malicious_mode},${malicious_strength},${root_onchain},${reject_round_on_error},${delegate_strict},${aggregate_verified_only},${min_verified_clients},${rc},${job_id},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  if [[ ${rc} -eq 0 && "${root_onchain}" == "1" ]]; then
    python scripts/supplement/export_nonrecursive_onchain_metrics.py --job-id "${job_id}" --project-root . > "${OUT_DIR}/logs/${name}_nonrec_export.log" 2>&1 || true
    python scripts/security_eval/gradient_inversion_dlg.py \
      --dataset "${dataset}" \
      --job-id "${job_id}" \
      --client-id 0 \
      --round-idx 0 \
      --proxy-model-type "${proxy}" \
      --iters 200 \
      --inv-lr 0.1 \
      --device cpu \
      --out-dir "${OUT_DIR}/privacy" > "${OUT_DIR}/logs/${name}_gradinv.log" 2>&1 || true
  fi
  return ${rc}
}

: > "${OUT_DIR}/manifests/file_cases.csv"
: > "${OUT_DIR}/manifests/chain_cases.csv"
echo "name,mode,dataset,n_clients,private_model,proxy_model,dp_flag,noise,n_rounds,n_epochs,file_gradient_aggregation,malicious_clients,malicious_mode,malicious_strength,rc,result_dir,log_file" >> "${OUT_DIR}/manifests/file_cases.csv"
echo "name,mode,dataset,n_clients,private_model,proxy_model,dp_flag,noise,n_rounds,malicious_clients,malicious_mode,malicious_strength,root_onchain,reject_round_on_error,delegate_strict,aggregate_verified_only,min_verified_clients,rc,job_id,log_file" >> "${OUT_DIR}/manifests/chain_cases.csv"

if [[ "${STAGE}" == "all" || "${STAGE}" == "prepare" || "${STAGE}" == "utility" || "${STAGE}" == "chain" || "${STAGE}" == "attack" || "${STAGE}" == "attack_file" || "${STAGE}" == "scale" ]]; then
  prepare_if_missing "${DATASET_8C}" "${PREPARE_CMD_8C[@]}"
  prepare_if_missing "${DATASET_4C}" "${PREPARE_CMD_4C[@]}"
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "utility" ]]; then
  run_file_case clean_file_nodp_8c30r "${DATASET_8C}" 8 "${PRIVATE_MODEL}" "${PROXY_MODEL}" 0 1.0 "${N_ROUNDS}" "${N_EPOCHS}" 0 "[]" none 0.0 || true
  run_file_case clean_file_dp_8c30r "${DATASET_8C}" 8 "${PRIVATE_MODEL}" "${PROXY_MODEL}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" "${N_ROUNDS}" "${N_EPOCHS}" 0 "[]" none 0.0 || true
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "chain" ]]; then
  run_chain_case clean_chain_dp_8c1r "${DATASET_8C}" 8 "${PRIVATE_MODEL}" "${PROXY_MODEL}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" 1 "[]" none 0.0 1 1 1 1 1 || true
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "scale" ]]; then
  run_file_case scale_clean_file_dp_4c30r "${DATASET_4C}" 4 "${PRIVATE_MODEL_ATTACK}" "${PROXY_MODEL_ATTACK}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" "${N_ROUNDS}" "${N_EPOCHS}" 0 "[]" none 0.0 || true
  run_file_case scale_clean_file_dp_8c30r "${DATASET_8C}" 8 "${PRIVATE_MODEL}" "${PROXY_MODEL}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" "${N_ROUNDS}" "${N_EPOCHS}" 0 "[]" none 0.0 || true
  run_chain_case scale_clean_chain_dp_4c1r "${DATASET_4C}" 4 "${PRIVATE_MODEL_ATTACK}" "${PROXY_MODEL_ATTACK}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" 1 "[]" none 0.0 1 1 1 1 1 || true
  run_chain_case scale_clean_chain_dp_8c1r "${DATASET_8C}" 8 "${PRIVATE_MODEL}" "${PROXY_MODEL}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" 1 "[]" none 0.0 1 1 1 1 1 || true
fi

if [[ "${STAGE}" == "all" || "${STAGE}" == "attack" || "${STAGE}" == "attack_file" ]]; then
  MAL_CLIENTS="$(ratio_to_clients "${ATTACK_RATIO}")"
  run_file_case attack_${ATTACK_MODE}_nogate_r${ATTACK_RATIO}_file_dp_4c30r "${DATASET_4C}" 4 "${PRIVATE_MODEL_ATTACK}" "${PROXY_MODEL_ATTACK}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" "${N_ROUNDS}" "${N_EPOCHS}" "${ATTACK_FILE_GRADIENT_AGGREGATION}" "${MAL_CLIENTS}" "${ATTACK_MODE}" "${ATTACK_STRENGTH}" || true
  if [[ "${STAGE}" != "attack_file" ]]; then
    run_chain_case attack_${ATTACK_MODE}_gate_r${ATTACK_RATIO}_chain_dp_4c30r "${DATASET_4C}" 4 "${PRIVATE_MODEL_ATTACK}" "${PROXY_MODEL_ATTACK}" "${USE_PRIVATE_SGD}" "${NOISE_MULTIPLIER}" "${N_ROUNDS}" "${MAL_CLIENTS}" "${ATTACK_MODE}" "${ATTACK_STRENGTH}" 0 "${ATTACK_GATE_REJECT_ROUND_ON_ERROR}" "${ATTACK_GATE_DELEGATE_STRICT}" "${ATTACK_GATE_AGGREGATE_VERIFIED_ONLY}" "${ATTACK_GATE_MIN_VERIFIED_CLIENTS}" || true
  fi
fi

log "suite completed: ${OUT_DIR}"
