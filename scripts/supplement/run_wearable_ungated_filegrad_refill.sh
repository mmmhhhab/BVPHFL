#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-results/wearable_ungated_filegrad_refill_${TS}}"
mkdir -p "${OUT_ROOT}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_ROOT}/driver.log"
}

run_case() {
  local dataset="$1"
  local ratio="$2"
  local out_dir="${OUT_ROOT}/${dataset}_attack_r${ratio}"
  log "start ${dataset} r${ratio} ungated file-gradient aggregation"
  env \
    SUITE_DATASET="${dataset}" \
    STAGE=attack_file \
    N_ROUNDS="${N_ROUNDS:-30}" \
    ATTACK_RATIO="${ratio}" \
    ATTACK_MODE="${ATTACK_MODE:-forged_submission}" \
    ATTACK_STRENGTH="${ATTACK_STRENGTH:-0.5}" \
    ATTACK_FILE_GRADIENT_AGGREGATION=1 \
    OUT_DIR="${out_dir}" \
    scripts/supplement/run_wearable_dp_chain_suite.sh
  python scripts/supplement/summarize_wearable_dp_chain_suite.py "${out_dir}" || true
  log "done ${dataset} r${ratio}: ${out_dir}"
}

for dataset in pamap2 wisdm507; do
  for ratio in 25 50 75; do
    run_case "${dataset}" "${ratio}"
  done
done

log "all done: ${OUT_ROOT}"
