#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/wisdm507_acc_tuned_100r_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests"
echo "${OUT_DIR}" > /tmp/wisdm507_acc_tuned_100r_last_dir.txt

MPI_TMP_BASE="${OUT_DIR}/mpi_tmp"
mkdir -p "${MPI_TMP_BASE}"
export TMPDIR="${MPI_TMP_BASE}"
export TMP="${MPI_TMP_BASE}"
export TEMP="${MPI_TMP_BASE}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

prepare_if_missing() {
  local ds="$1"; shift
  if [[ -f "datasets/${ds}/manifest.json" ]]; then
    log "dataset ready: ${ds}"
    return 0
  fi
  log "prepare dataset: ${ds}"
  "$@" | tee -a "${OUT_DIR}/driver.log"
}

run_file_case() {
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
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
    --mca orte_tmpdir_base "${MPI_TMP_BASE}" \
    --mca opal_tmpdir_base "${MPI_TMP_BASE}" \
    -n "${n_clients}" python run_exp.py \
      --comm_backend file \
      --dataset "${dataset}" \
      --algorithm ProxyFL \
      --seed 0 \
      --partition_type class \
      --n_clients "${n_clients}" \
      --n_client_data 4244 \
      --private_model_type cnn1 \
      --proxy_model_type cnn1 \
      --use_private_SGD 1 \
      --noise_multiplier 0.3 \
      --l2_norm_clip 1.0 \
      --optimizer adam \
      --optimizer_type adam \
      --lr 0.001 \
      --dml_weight 0.1 \
      --major_percent 0.3 \
      --n_epochs 3 \
      --n_rounds 100 \
      --batch_size 128 \
      --verbose 1 \
      --file_gradient_aggregation 0 \
      --malicious_clients "[]" \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 \
      --num_classes 18 \
      --ce_weight_priv 0.6 \
      --kl_weight_priv 0.2 \
      --mse_weight_priv 0.2 \
      --ce_weight_proxy 0.6 \
      --kl_weight_proxy 0.2 \
      --mse_weight_proxy 0.2 \
      --temperature 2.0 \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},${dataset},${n_clients},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

: > "${OUT_DIR}/manifests/file_cases.csv"
echo "name,dataset,n_clients,rc,result_dir,log_file" >> "${OUT_DIR}/manifests/file_cases.csv"

prepare_if_missing "fed_wisdm_watch_4c_paper"  python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_4c_paper --n-clients 4 --seed 0 --clean
prepare_if_missing "fed_wisdm_watch_8c_paper"  python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_8c_paper --n-clients 8 --seed 0 --clean
prepare_if_missing "fed_wisdm_watch_16c_scale" python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_16c_scale --n-clients 16 --seed 0 --clean
prepare_if_missing "fed_wisdm_watch_32c_scale" python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_32c_scale --n-clients 32 --seed 0 --clean

run_file_case wisdm507_tuned_file_dp_4c100r  fed_wisdm_watch_4c_paper 4 || true
run_file_case wisdm507_tuned_file_dp_8c100r  fed_wisdm_watch_8c_paper 8 || true
run_file_case wisdm507_tuned_file_dp_16c100r fed_wisdm_watch_16c_scale 16 || true
run_file_case wisdm507_tuned_file_dp_32c100r fed_wisdm_watch_32c_scale 32 || true

log "all done: ${OUT_DIR}"
