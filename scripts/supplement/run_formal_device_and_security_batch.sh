#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="results/formal_device_and_security_batch_${TS}"
mkdir -p "${LOG_DIR}"
echo "${LOG_DIR}" > /tmp/formal_device_and_security_batch_last_dir.txt

log(){ echo "[$(date '+%F %T')] $*" | tee -a "${LOG_DIR}/driver.log"; }

log "start device profile suite (full)"
SUITE_MODE=full OUT_DIR="results/device_profile_suite_${TS}" bash scripts/supplement/run_device_profile_suite.sh \
  > "${LOG_DIR}/device_profile_suite.log" 2>&1
log "device profile suite done"

log "start security five-attacks formal batch"
OUT_DIR="results/security_five_attacks_ctu_${TS}" bash scripts/supplement/run_security_five_attacks_formal.sh \
  > "${LOG_DIR}/security_five_attacks.log" 2>&1
log "security five-attacks formal batch done"

log "all formal batches completed"
