#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_BASE="${OUT_BASE:-results/local4_forged30_${TS}}"
mkdir -p "${OUT_BASE}"

echo "OUT_BASE=${OUT_BASE}" | tee "${OUT_BASE}/driver.log"

run_one() {
  local ds="$1"; local nc="$2"; local batch="$3"; local out="$4"
  echo "[$(date '+%F %T')] start ${ds} nc=${nc}" | tee -a "${OUT_BASE}/driver.log"
  TS="${TS}_${ds}" \
  OUT_DIR="${out}" \
  DATASET="${ds}" \
  N_CLIENTS="${nc}" \
  N_ROUNDS=30 \
  N_EPOCHS=1 \
  BATCH_SIZE="${batch}" \
  PRIVATE_MODEL=cnn1 \
  PROXY_MODEL=cnn1 \
  OPTIMIZER=sgd \
  OPTIMIZER_TYPE=sgd \
  LR=0.01 \
  DML_WEIGHT=0.2 \
  MAJOR_PERCENT=0.3 \
  USE_PRIVATE_SGD=1 \
  ATTACK_MODE=forged_submission \
  ATTACK_STRENGTH=0.5 \
  ATTACK_RATIOS=25,50 \
  bash scripts/supplement/run_chain_gated_vs_ungated_accuracy.sh | tee -a "${OUT_BASE}/driver.log"
  echo "[$(date '+%F %T')] done ${ds}" | tee -a "${OUT_BASE}/driver.log"
}

run_one fed_ninfea_8c 8 128 "${OUT_BASE}/ninfea"
run_one fed_ctu_uhb_ctg_8c 8 128 "${OUT_BASE}/ctu"
run_one fed_wesad_female_3c 3 128 "${OUT_BASE}/wesad_female"
run_one fed_ppg_dalia_female_8c 8 128 "${OUT_BASE}/ppg_female"

echo "ALL_DONE ${OUT_BASE}" | tee -a "${OUT_BASE}/driver.log"
