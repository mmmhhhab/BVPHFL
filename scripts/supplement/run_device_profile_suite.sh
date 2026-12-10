#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/device_profile_suite_${TS}}"
SUITE_MODE="${SUITE_MODE:-quick}"    # quick | full | custom
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-0.5}"
mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"
echo "${OUT_DIR}" > /tmp/device_profile_suite_last_dir.txt

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

manifest="${OUT_DIR}/manifest.csv"
echo 'name,category,dataset,n_clients,n_rounds,out_case_dir,returncode,command_file' > "${manifest}"

run_profile_case(){
  local name="$1"; shift
  local category="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local n_rounds="$1"; shift
  local case_dir="${OUT_DIR}/${name}"
  local cmd_file="${case_dir}/command.sh"
  mkdir -p "${case_dir}"
  printf '%s\n' "$*" > "${cmd_file}"
  chmod +x "${cmd_file}"
  log "start case: ${name} (${category})"
  set +e
  python scripts/device_profile.py \
    --name "${name}" \
    --out-dir "${case_dir}" \
    --sample-interval "${SAMPLE_INTERVAL}" \
    -- bash "${cmd_file}"
  local rc=$?
  set -e
  echo "${name},${category},${dataset},${n_clients},${n_rounds},${case_dir},${rc},${cmd_file}" >> "${manifest}"
  log "done case: ${name} (rc=${rc})"
}

make_file_train_cmd(){
  local dataset="$1" n_clients="$2" n_client_data="$3" priv="$4" proxy="$5" batch="$6" lr="$7" num_classes="$8" n_rounds="$9"
  cat <<CMD
cd "${ROOT_DIR}"
exec mpiexec --oversubscribe \
  --mca pml ob1 \
  --mca btl self,vader \
  --mca btl_vader_single_copy_mechanism none \
  --mca oob_tcp_if_include lo \
  --mca btl_tcp_if_include lo \
  -n "${n_clients}" python run_exp.py \
    --comm_backend file \
    --dataset "${dataset}" \
    --algorithm ProxyFL \
    --seed 0 \
    --partition_type class \
    --n_clients "${n_clients}" \
    --n_client_data "${n_client_data}" \
    --private_model_type "${priv}" \
    --proxy_model_type "${proxy}" \
    --use_private_SGD 1 \
    --noise_multiplier 1.0 \
    --l2_norm_clip 1.0 \
    --optimizer sgd \
    --optimizer_type sgd \
    --lr "${lr}" \
    --dml_weight 0.2 \
    --major_percent 0.3 \
    --n_epochs 1 \
    --n_rounds "${n_rounds}" \
    --batch_size "${batch}" \
    --verbose 1 \
    --file_gradient_aggregation 0 \
    --malicious_clients '[]' \
    --malicious_mode none \
    --malicious_strength 0.0 \
    --label_flip_prob 0.0 \
    --num_classes "${num_classes}" \
    --malicious_rounds_mode all \
    --malicious_rounds_ratio 0.0 \
    --ce_weight_priv 0.0 \
    --kl_weight_priv 1.0 \
    --mse_weight_priv 0.0 \
    --ce_weight_proxy 0.2 \
    --kl_weight_proxy 0.4 \
    --mse_weight_proxy 0.4 \
    --temperature 2.0 \
    --result_path "${OUT_DIR}/${dataset}_file_profile_result"
CMD
}

make_chain_proof_cmd(){
  local name="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" batch="$7" lr="$8" num_classes="$9" rust_k="${10}" root_k="${11}" n_rounds="${12}"
  local abs_key_pattern="${ROOT_DIR}/keys/client_{rank}.key"
  cat <<CMD
cd "${ROOT_DIR}"
export JOB_ID="${name}_${TS}"
export DATASET="${dataset}"
export N_CLIENTS="${n_clients}"
export N_ROUNDS="${n_rounds}"
export N_EPOCHS=1
export BATCH_SIZE="${batch}"
export N_CLIENT_DATA="${n_client_data}"
export PARTITION_TYPE=class
export ALGORITHM=ProxyFL
export PRIVATE_MODEL="${priv}"
export PROXY_MODEL="${proxy}"
export OPTIMIZER=sgd
export OPTIMIZER_TYPE=sgd
export LR="${lr}"
export DML_WEIGHT=0.2
export MAJOR_PERCENT=0.3
export USE_PRIVATE_SGD=1
export NOISE_MULTIPLIER=1.0
export L2_NORM_CLIP=1.0
export NUM_CLASSES="${num_classes}"
export MALICIOUS_CLIENTS='[]'
export MALICIOUS_MODE=none
export MALICIOUS_STRENGTH=0
export LABEL_FLIP_PROB=0
export MALICIOUS_ROUNDS_MODE=all
export MALICIOUS_ROUNDS_RATIO=0
export CHAIN_USE_IPFS=0
export ENCRYPT_PAYLOADS=0
export CHAIN_REQUIRE_ZK_VERIFY=1
export CHAIN_REQUIRE_SIGNATURE=1
export DELEGATE_REQUIRE_SIGNATURE=1
export DELEGATE_REQUIRE_GRADIENT_HASH=1
export CHAIN_SIGNING_KEY="${abs_key_pattern}"
export CHAIN_MIN_VERIFIED_CLIENTS="${n_clients}"
export REJECT_ROUND_ON_ERROR=1
export AGGREGATE_VERIFIED_ONLY=1
export DELEGATE_STRICT=1
export DELEGATE_VERIFY_PROOF=1
export RUST_PROVE_VERIFY_EACH_ROUND=1
export RUST_VERIFY_EACH_ROUND=0
export RUST_POST_TRAIN_PROVE_VERIFY=0
export RUST_K="${rust_k}"
export RUST_K_MAX="${rust_k}"
export RUST_ROUND_ROOT_ONLY_VERIFY=1
export RUST_ROUND_ROOT_VERIFY_LOCAL=1
export RUST_ROUND_ROOT_K="${root_k}"
export RUST_ROUND_ROOT_K_MAX="$((root_k+2))"
export RUST_PROVE_PARALLELISM=1
export VERIFY_STRICT_VK_HASH=0
export CHAIN_VERIFY_ROOT_ONCHAIN=1
export CHAIN_REQUIRE_ROOT_ONCHAIN=1
export ONCHAIN_VERIFY_MODE=both
export HALO2_EVM_SAFE_VERIFIER=1
export ONCHAIN_WRITE_RESULT=0
exec bash run_chain_agg_verify.sh
CMD
}

# Default experiment matrix: representative per-round overhead, not full paper reruns.
CASES=()
case "${SUITE_MODE}" in
  quick)
    CASES+=("ctu|fed_ctu_uhb_ctg_8c|8|4914|cnn1|cnn1|128|0.01|2|18|18")
    CASES+=("maternal|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|32|0.05|3|18|17")
    TRAIN_ROUNDS="${TRAIN_ROUNDS:-1}"
    PROOF_ROUNDS="${PROOF_ROUNDS:-1}"
    ;;
  full)
    CASES+=("ninfea|fed_ninfea_8c|8|28270|cnn1|cnn1|128|0.01|2|18|18")
    CASES+=("ctu|fed_ctu_uhb_ctg_8c|8|4914|cnn1|cnn1|128|0.01|2|18|18")
    CASES+=("ppg|fed_ppg_dalia_female_8c|8|232|cnn1|cnn1|128|0.01|4|18|18")
    CASES+=("maternal|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|32|0.05|3|18|17")
    TRAIN_ROUNDS="${TRAIN_ROUNDS:-1}"
    PROOF_ROUNDS="${PROOF_ROUNDS:-1}"
    ;;
  custom)
    if [[ -z "${CUSTOM_CASES:-}" ]]; then
      echo "[ERROR] SUITE_MODE=custom requires CUSTOM_CASES" >&2
      exit 2
    fi
    IFS=';' read -r -a CASES <<< "${CUSTOM_CASES}"
    TRAIN_ROUNDS="${TRAIN_ROUNDS:-1}"
    PROOF_ROUNDS="${PROOF_ROUNDS:-1}"
    ;;
  *)
    echo "[ERROR] unsupported SUITE_MODE=${SUITE_MODE}" >&2
    exit 2
    ;;
esac

for row in "${CASES[@]}"; do
  IFS='|' read -r tag dataset n_clients n_client_data priv proxy batch lr num_classes rust_k root_k <<< "${row}"
  run_profile_case "${tag}_file_train_${TRAIN_ROUNDS}r" "file_train" "${dataset}" "${n_clients}" "${TRAIN_ROUNDS}" \
    "$(make_file_train_cmd "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${TRAIN_ROUNDS}")"
  run_profile_case "${tag}_chain_proof_${PROOF_ROUNDS}r" "chain_proof" "${dataset}" "${n_clients}" "${PROOF_ROUNDS}" \
    "$(make_chain_proof_cmd "${tag}_chain_proof_${PROOF_ROUNDS}r" "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${rust_k}" "${root_k}" "${PROOF_ROUNDS}")"
done

python scripts/supplement/summarize_device_profile_suite.py --suite-dir "${OUT_DIR}"
log "device profile suite done: ${OUT_DIR}"
