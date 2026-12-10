#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/local4_real_suite_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/clean" "${OUT_DIR}/chain" "${OUT_DIR}/security"

echo "OUT_DIR=${OUT_DIR}" | tee "${OUT_DIR}/driver.log"

# dataset, n_clients, attack_clients_json, attack_label
CASES=(
  "fed_ninfea_8c|8|[0,1]|25%"
  "fed_ctu_uhb_ctg_8c|8|[0,1]|25%"
  "fed_wesad_female_3c|3|[0]|33%"
  "fed_ppg_dalia_female_8c|8|[0,1]|25%"
)

MPI_BASE=(mpiexec --oversubscribe --mca pml ob1 --mca btl self,vader --mca btl_vader_single_copy_mechanism none --mca oob_tcp_if_include lo --mca btl_tcp_if_include lo)

copy_metrics() {
  local prefix="$1"
  cp -f metrics/summary_seed_0_client_0.csv "${prefix}_summary.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_0_client_0.csv "${prefix}_round.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_0_client_0.csv "${prefix}_comm.csv" 2>/dev/null || true
}

run_clean_dp() {
  local ds="$1" nc="$2"
  local log="${OUT_DIR}/logs/${ds}_clean30_dp.log"
  echo "[clean] ${ds}" | tee -a "${OUT_DIR}/driver.log"
  rm -f metrics/summary_seed_0_client_0.csv metrics/round_metrics_seed_0_client_0.csv metrics/comm_metrics_seed_0_client_0.csv || true
  "${MPI_BASE[@]}" -n "${nc}" python run_exp.py \
    --comm_backend file \
    --dataset "${ds}" \
    --algorithm ProxyFL \
    --partition_type class \
    --private_model_type cnn1 \
    --proxy_model_type cnn1 \
    --optimizer sgd \
    --optimizer_type sgd \
    --lr 0.01 \
    --dml_weight 0.2 \
    --major_percent 0.3 \
    --use_private_SGD 1 \
    --noise_multiplier 1.0 \
    --l2_norm_clip 1.0 \
    --n_clients "${nc}" \
    --n_rounds 30 \
    --n_epochs 1 \
    --batch_size 128 \
    --seed 0 --verbose 1 >"${log}" 2>&1
  copy_metrics "${OUT_DIR}/clean/${ds}"
}

run_recursive_chain() {
  local ds="$1" nc="$2"
  local job_id="${ds}_chain1_${TS}"
  local log="${OUT_DIR}/logs/${ds}_chain1_recursive.log"
  echo "[chain-rec] ${ds}" | tee -a "${OUT_DIR}/driver.log"
  rm -f metrics/summary_seed_0_client_0.csv metrics/round_metrics_seed_0_client_0.csv metrics/comm_metrics_seed_0_client_0.csv || true
  env JOB_ID="${job_id}" DATASET="${ds}" N_CLIENTS="${nc}" N_ROUNDS=1 N_EPOCHS=1 BATCH_SIZE=128 \
    PARTITION_TYPE=class ALGORITHM=ProxyFL PRIVATE_MODEL=cnn1 PROXY_MODEL=cnn1 OPTIMIZER=sgd OPTIMIZER_TYPE=sgd LR=0.01 \
    USE_PRIVATE_SGD=1 NOISE_MULTIPLIER=1.0 L2_NORM_CLIP=1.0 DML_WEIGHT=0.2 MAJOR_PERCENT=0.3 SEED=0 VERBOSE=1 \
    CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY=1 REJECT_ROUND_ON_ERROR=1 AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS=1 CHAIN_REQUIRE_SIGNATURE=0 DELEGATE_REQUIRE_SIGNATURE=0 DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=1 DELEGATE_VERIFY_PROOF=1 RUST_PROVE_VERIFY_EACH_ROUND=1 RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 RUST_PROOF_TYPE=training RUST_K=18 RUST_K_MAX=18 RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 RUST_TRAINING_USE_WITNESS=1 RUST_ROUND_ROOT_ONLY_VERIFY=1 RUST_ROUND_ROOT_K=17 \
    RUST_ROUND_ROOT_K_MAX=20 CHAIN_VERIFY_ROOT_ONCHAIN=1 CHAIN_REQUIRE_ROOT_ONCHAIN=1 ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 HALO2_EVM_SAFE_VERIFIER=1 CHAIN_GRADIENT_TIMEOUT=1800 bash run_chain_agg_verify.sh >"${log}" 2>&1
  copy_metrics "${OUT_DIR}/chain/${ds}_recursive"
  echo "${job_id}" > "${OUT_DIR}/chain/${ds}_job_id.txt"
  python scripts/supplement/export_nonrecursive_onchain_metrics.py --job-id "${job_id}" --project-root . > "${OUT_DIR}/logs/${ds}_chain1_nonrec_export.log" 2>&1
}

run_security_ungated() {
  local ds="$1" nc="$2" mal="$3"
  local log="${OUT_DIR}/logs/${ds}_security_ungated.log"
  local job_id="${ds}_sec_ungated_${TS}"
  local result_dir="${OUT_DIR}/security/${ds}_ungated_chain"
  local payload_dir="${OUT_DIR}/security/payloads_${ds}_ungated"
  echo "[sec-ungated] ${ds}" | tee -a "${OUT_DIR}/driver.log"
  rm -f metrics/summary_seed_0_client_0.csv metrics/round_metrics_seed_0_client_0.csv metrics/comm_metrics_seed_0_client_0.csv || true
  "${MPI_BASE[@]}" -n "${nc}" python run_exp.py \
      --comm_backend chain \
      --job_id "${job_id}" \
      --payload_dir "${payload_dir}" \
      --result_path "${result_dir}" \
      --zk_proof_dir "${result_dir}/proof" \
      --dataset "${ds}" \
      --algorithm ProxyFL \
      --partition_type class \
      --private_model_type cnn1 \
      --proxy_model_type cnn1 \
      --optimizer sgd \
      --optimizer_type sgd \
      --lr 0.01 \
      --dml_weight 0.2 \
      --major_percent 0.3 \
      --use_private_SGD 1 \
      --noise_multiplier 1.0 \
      --l2_norm_clip 1.0 \
      --n_clients "${nc}" \
      --n_rounds 1 \
      --n_epochs 1 \
      --batch_size 128 \
      --chain_use_ipfs 0 \
      --encrypt_payloads 0 \
      --chain_require_zk_verify 0 \
      --chain_gradient_timeout 1800 \
      --chain_gradient_poll_interval 0.5 \
      --chain_min_verified_clients 1 \
      --chain_signing_key "${ROOT_DIR}/keys/client_{rank}.key" \
      --chain_require_signature 0 \
      --seed 0 \
      --verbose 1 \
      --malicious_clients "${mal}" \
      --malicious_mode forged_submission \
      --malicious_strength 0.5 \
      --label_flip_prob 0 \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 >"${log}" 2>&1
  copy_metrics "${OUT_DIR}/security/${ds}_ungated"
}

run_security_gated() {
  local ds="$1" nc="$2" mal="$3"
  local job_id="${ds}_sec_gated_${TS}"
  local log="${OUT_DIR}/logs/${ds}_security_gated.log"
  echo "[sec-gated] ${ds}" | tee -a "${OUT_DIR}/driver.log"
  rm -f metrics/summary_seed_0_client_0.csv metrics/round_metrics_seed_0_client_0.csv metrics/comm_metrics_seed_0_client_0.csv || true
  env JOB_ID="${job_id}" DATASET="${ds}" N_CLIENTS="${nc}" N_ROUNDS=1 N_EPOCHS=1 BATCH_SIZE=128 \
    PARTITION_TYPE=class ALGORITHM=ProxyFL PRIVATE_MODEL=cnn1 PROXY_MODEL=cnn1 OPTIMIZER=sgd OPTIMIZER_TYPE=sgd LR=0.01 \
    USE_PRIVATE_SGD=1 NOISE_MULTIPLIER=1.0 L2_NORM_CLIP=1.0 DML_WEIGHT=0.2 MAJOR_PERCENT=0.3 SEED=0 VERBOSE=1 \
    MALICIOUS_CLIENTS="${mal}" MALICIOUS_MODE=forged_submission MALICIOUS_STRENGTH=0.5 LABEL_FLIP_PROB=0 MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY=1 REJECT_ROUND_ON_ERROR=1 AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS=1 CHAIN_REQUIRE_SIGNATURE=0 DELEGATE_REQUIRE_SIGNATURE=0 DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=1 DELEGATE_VERIFY_PROOF=1 RUST_PROVE_VERIFY_EACH_ROUND=1 RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 RUST_PROOF_TYPE=training RUST_K=18 RUST_K_MAX=18 RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 RUST_TRAINING_USE_WITNESS=1 RUST_ROUND_ROOT_ONLY_VERIFY=1 RUST_ROUND_ROOT_K=17 \
    RUST_ROUND_ROOT_K_MAX=20 CHAIN_VERIFY_ROOT_ONCHAIN=1 CHAIN_REQUIRE_ROOT_ONCHAIN=1 ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 HALO2_EVM_SAFE_VERIFIER=1 CHAIN_GRADIENT_TIMEOUT=1800 bash run_chain_agg_verify.sh >"${log}" 2>&1
  copy_metrics "${OUT_DIR}/security/${ds}_gated"
  echo "${job_id}" > "${OUT_DIR}/security/${ds}_gated_job_id.txt"
}

for spec in "${CASES[@]}"; do
  IFS='|' read -r ds nc mal ratio <<<"${spec}"
  run_clean_dp "$ds" "$nc"
done

for spec in "${CASES[@]}"; do
  IFS='|' read -r ds nc mal ratio <<<"${spec}"
  run_recursive_chain "$ds" "$nc"
done

for spec in "${CASES[@]}"; do
  IFS='|' read -r ds nc mal ratio <<<"${spec}"
  run_security_ungated "$ds" "$nc" "$mal"
  run_security_gated "$ds" "$nc" "$mal"
done

echo "DONE ${OUT_DIR}" | tee -a "${OUT_DIR}/driver.log"
