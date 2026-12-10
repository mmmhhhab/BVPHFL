#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

: "${REMOTE_HOST:?set REMOTE_HOST, e.g. 192.168.1.23 or jetson.local}"
REMOTE_USER="${REMOTE_USER:-$USER}"
REMOTE_PROJECT_DIR="${REMOTE_PROJECT_DIR:-~/proxyzk_work/代码}"
REMOTE_SHELL="${REMOTE_SHELL:-bash}"
REMOTE_LABEL="${REMOTE_LABEL:-real_edge_device}"
PROFILE_SCOPE="${PROFILE_SCOPE:-quick2}"
DEVICE_LABEL="${DEVICE_LABEL:-$REMOTE_LABEL}"
TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
REMOTE_OUT_BASENAME="${REMOTE_OUT_BASENAME:-real_edge_profile_${TS}_${REMOTE_LABEL}}"
LOCAL_COLLECT_DIR="${LOCAL_COLLECT_DIR:-results/remote_edge_collect_${TS}_${REMOTE_LABEL}}"
ENABLE_SYNC="${ENABLE_SYNC:-0}"
REMOTE_DEVICE_KIND="${REMOTE_DEVICE_KIND:-generic_linux_arm}"

mkdir -p "${LOCAL_COLLECT_DIR}"

log(){
  echo "[$(date '+%F %T')] $*"
}

if [[ "${ENABLE_SYNC}" == "1" ]]; then
  log "rsync project -> ${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PROJECT_DIR}"
  rsync -az --delete \
    --exclude '.git' \
    --exclude 'results' \
    --exclude '__pycache__' \
    --exclude 'target' \
    ./ "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PROJECT_DIR}/"
fi

REMOTE_CMD=$(cat <<EOF
set -euo pipefail
cd ${REMOTE_PROJECT_DIR}
export TS=${TS}
export OUT_DIR=results/${REMOTE_OUT_BASENAME}
export PROFILE_SCOPE=${PROFILE_SCOPE}
export DEVICE_LABEL=${DEVICE_LABEL}
POWER_PID=""
if command -v tegrastats >/dev/null 2>&1; then
  tegrastats --interval 1000 > "\${OUT_DIR}/tegrastats.log" 2>&1 &
  POWER_PID=$!
fi
cleanup(){
  if [[ -n "\${POWER_PID}" ]]; then
    kill "\${POWER_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT
${REMOTE_SHELL} scripts/supplement/run_real_edge_profile.sh
if [[ -f "\${OUT_DIR}/real_edge_profile_summary.csv" && -f "\${OUT_DIR}/tegrastats.log" ]]; then
  python scripts/supplement/merge_real_edge_remote_power.py --suite-dir "\${OUT_DIR}" --device-kind ${REMOTE_DEVICE_KIND} || true
fi
printf '%s\n' "\${OUT_DIR}"
EOF
)

log "run remote edge profile on ${REMOTE_USER}@${REMOTE_HOST}"
REMOTE_OUT=$(ssh "${REMOTE_USER}@${REMOTE_HOST}" "${REMOTE_CMD}")
REMOTE_OUT=$(printf '%s\n' "$REMOTE_OUT" | tail -n 1)
log "remote out dir: ${REMOTE_OUT}"

scp -r "${REMOTE_USER}@${REMOTE_HOST}:${REMOTE_PROJECT_DIR}/${REMOTE_OUT}" "${LOCAL_COLLECT_DIR}/"

log "collected to ${LOCAL_COLLECT_DIR}"
log "summary md: ${LOCAL_COLLECT_DIR}/$(basename "${REMOTE_OUT}")/real_edge_profile_summary.md"
if [[ -f "${LOCAL_COLLECT_DIR}/$(basename "${REMOTE_OUT}")/real_edge_profile_summary_measured_power.md" ]]; then
  log "measured-power md: ${LOCAL_COLLECT_DIR}/$(basename "${REMOTE_OUT}")/real_edge_profile_summary_measured_power.md"
fi
