#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

WAIT_PID="${WAIT_PID:-}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-results/wearable_followup_${TS}}"
LOG_FILE="${LOG_FILE:-/tmp/wearable_followup_${TS}.log}"
mkdir -p "${OUT_ROOT}"

after_wait() {
  local dataset="$1"
  local -a common=(ATTACK_MODE=forged_submission ATTACK_STRENGTH=0.5 ATTACK_GATE_REJECT_ROUND_ON_ERROR=0 ATTACK_GATE_DELEGATE_STRICT=0 ATTACK_GATE_AGGREGATE_VERIFIED_ONLY=1 ATTACK_GATE_MIN_VERIFIED_CLIENTS=3)

  env SUITE_DATASET="${dataset}" STAGE=attack N_ROUNDS=30 ATTACK_RATIO=50 OUT_DIR="${OUT_ROOT}/${dataset}_attack_r50" "${common[@]}" scripts/supplement/run_wearable_dp_chain_suite.sh
  python scripts/supplement/summarize_wearable_dp_chain_suite.py "${OUT_ROOT}/${dataset}_attack_r50"

  env SUITE_DATASET="${dataset}" STAGE=attack N_ROUNDS=30 ATTACK_RATIO=75 OUT_DIR="${OUT_ROOT}/${dataset}_attack_r75" "${common[@]}" scripts/supplement/run_wearable_dp_chain_suite.sh
  python scripts/supplement/summarize_wearable_dp_chain_suite.py "${OUT_ROOT}/${dataset}_attack_r75"

  env SUITE_DATASET="${dataset}" STAGE=scale N_ROUNDS=30 OUT_DIR="${OUT_ROOT}/${dataset}_scale_recursion" scripts/supplement/run_wearable_dp_chain_suite.sh
  python scripts/supplement/summarize_wearable_dp_chain_suite.py "${OUT_ROOT}/${dataset}_scale_recursion"
}

{
  echo "[$(date '+%F %T')] followup queue started"
  if [[ -n "${WAIT_PID}" ]]; then
    echo "[$(date '+%F %T')] waiting for PID=${WAIT_PID}"
    while kill -0 "${WAIT_PID}" >/dev/null 2>&1; do
      sleep 30
    done
    echo "[$(date '+%F %T')] wait finished for PID=${WAIT_PID}"
  fi

  after_wait pamap2
  after_wait wisdm507

  echo "[$(date '+%F %T')] followup queue completed"
} >> "${LOG_FILE}" 2>&1
