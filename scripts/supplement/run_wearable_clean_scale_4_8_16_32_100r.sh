#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/wearable_clean_scale_4_8_16_32_100r_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests"
echo "${OUT_DIR}" > /tmp/wearable_clean_scale_4_8_16_32_100r_last_dir.txt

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
  local n_client_data="$1"; shift
  local priv="$1"; shift
  local proxy="$1"; shift
  local noise="$1"; shift
  local n_epochs="$1"; shift
  local batch_size="$1"; shift
  local lr="$1"; shift
  local num_classes="$1"; shift
  local ce_priv="$1"; shift
  local kl_priv="$1"; shift
  local mse_priv="$1"; shift
  local ce_proxy="$1"; shift
  local kl_proxy="$1"; shift
  local mse_proxy="$1"; shift
  local temp="$1"; shift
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
      --n_client_data "${n_client_data}" \
      --private_model_type "${priv}" \
      --proxy_model_type "${proxy}" \
      --use_private_SGD 1 \
      --noise_multiplier "${noise}" \
      --l2_norm_clip 1.0 \
      --optimizer sgd \
      --optimizer_type sgd \
      --lr "${lr}" \
      --dml_weight 0.2 \
      --major_percent 0.3 \
      --n_epochs "${n_epochs}" \
      --n_rounds 100 \
      --batch_size "${batch_size}" \
      --verbose 1 \
      --file_gradient_aggregation 0 \
      --malicious_clients "[]" \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0.0 \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 \
      --num_classes "${num_classes}" \
      --ce_weight_priv "${ce_priv}" \
      --kl_weight_priv "${kl_priv}" \
      --mse_weight_priv "${mse_priv}" \
      --ce_weight_proxy "${ce_proxy}" \
      --kl_weight_proxy "${kl_proxy}" \
      --mse_weight_proxy "${mse_proxy}" \
      --temperature "${temp}" \
      --result_path "${result_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e
  echo "${name},file,${dataset},${n_clients},${priv},${proxy},${rc},${result_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return ${rc}
}

: > "${OUT_DIR}/manifests/file_cases.csv"
echo "name,mode,dataset,n_clients,private_model,proxy_model,rc,result_dir,log_file" >> "${OUT_DIR}/manifests/file_cases.csv"

# datasets
prepare_if_missing "fed_pamap2_4c_paper_seed1"  python scripts/federated_datasets/prepare_fed_pamap2.py --out-name fed_pamap2_4c_paper_seed1 --n-clients 4 --seed 1 --clean
prepare_if_missing "fed_pamap2_8c_paper_seed1"  python scripts/federated_datasets/prepare_fed_pamap2.py --out-name fed_pamap2_8c_paper_seed1 --n-clients 8 --seed 1 --clean
prepare_if_missing "fed_pamap2_16c_scale_seed1" python scripts/federated_datasets/prepare_fed_pamap2.py --out-name fed_pamap2_16c_scale_seed1 --n-clients 16 --seed 1 --clean
prepare_if_missing "fed_pamap2_32c_scale_seed1" python scripts/federated_datasets/prepare_fed_pamap2.py --out-name fed_pamap2_32c_scale_seed1 --n-clients 32 --seed 1 --clean

prepare_if_missing "fed_wisdm_watch_4c_paper"   python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_4c_paper --n-clients 4 --seed 0 --clean
prepare_if_missing "fed_wisdm_watch_8c_paper"   python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_8c_paper --n-clients 8 --seed 0 --clean
prepare_if_missing "fed_wisdm_watch_16c_scale"  python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_16c_scale --n-clients 16 --seed 0 --clean
prepare_if_missing "fed_wisdm_watch_32c_scale"  python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_32c_scale --n-clients 32 --seed 0 --clean

# PAMAP2: keep prior clean-DP setting, extend to 100 rounds
run_file_case pamap2_clean_file_dp_4c100r  fed_pamap2_4c_paper_seed1  4  4000 mlp  cnn1 1.0 1 128 0.01 12 0.4 0.2 0.4 0.0 1.0 0.0 2.0 || true
run_file_case pamap2_clean_file_dp_8c100r  fed_pamap2_8c_paper_seed1  8  4000 mlp  cnn1 1.0 1 128 0.01 12 0.4 0.2 0.4 0.0 1.0 0.0 2.0 || true
run_file_case pamap2_clean_file_dp_16c100r fed_pamap2_16c_scale_seed1 16 4000 mlp  cnn1 1.0 1 128 0.01 12 0.4 0.2 0.4 0.0 1.0 0.0 2.0 || true
run_file_case pamap2_clean_file_dp_32c100r fed_pamap2_32c_scale_seed1 32 4000 mlp  cnn1 1.0 1 128 0.01 12 0.4 0.2 0.4 0.0 1.0 0.0 2.0 || true

# WISDM-507: keep prior clean-DP setting, extend to 100 rounds
run_file_case wisdm507_clean_file_dp_4c100r  fed_wisdm_watch_4c_paper  4  4244 cnn1 cnn1 0.5 2 128 0.01 18 0.4 0.2 0.4 0.2 0.4 0.4 2.0 || true
run_file_case wisdm507_clean_file_dp_8c100r  fed_wisdm_watch_8c_paper  8  4244 cnn1 cnn1 0.5 2 128 0.01 18 0.4 0.2 0.4 0.2 0.4 0.4 2.0 || true
run_file_case wisdm507_clean_file_dp_16c100r fed_wisdm_watch_16c_scale 16 4244 cnn1 cnn1 0.5 2 128 0.01 18 0.4 0.2 0.4 0.2 0.4 0.4 2.0 || true
run_file_case wisdm507_clean_file_dp_32c100r fed_wisdm_watch_32c_scale 32 4244 cnn1 cnn1 0.5 2 128 0.01 18 0.4 0.2 0.4 0.2 0.4 0.4 2.0 || true

log "all done: ${OUT_DIR}"
