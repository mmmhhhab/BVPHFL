#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

ANDROID_DIR="${ANDROID_DIR:-/sdcard/Download/zkhfl_android}"
LOCAL_OUT="${LOCAL_OUT:-results/android_phone_profile_$(date +%Y%m%d_%H%M%S)}"
DATASET_DIR="${DATASET_DIR:-datasets/fed_maternal_health_4c}"
CLIENT_ID="${CLIENT_ID:-0}"
BATCH_SIZE="${BATCH_SIZE:-16}"
HIDDEN_DIM="${HIDDEN_DIM:-32}"
SEED="${SEED:-0}"
LR="${LR:-0.01}"
N_RUNS="${N_RUNS:-1}"

mkdir -p "${LOCAL_OUT}/assets"

python scripts/supplement/prepare_android_edge_assets.py \
  --dataset-dir "${DATASET_DIR}" \
  --client-id "${CLIENT_ID}" \
  --batch-size "${BATCH_SIZE}" \
  --hidden-dim "${HIDDEN_DIM}" \
  --seed "${SEED}" \
  --out-dir "${LOCAL_OUT}/assets" >/dev/null

adb shell "mkdir -p ${ANDROID_DIR} ${ANDROID_DIR}/android_edge_output"
adb push scripts/supplement/android_edge_profile.py "${ANDROID_DIR}/android_edge_profile.py" >/dev/null
adb push "${LOCAL_OUT}/assets/input_batch.npz" "${ANDROID_DIR}/input_batch.npz" >/dev/null
adb push "${LOCAL_OUT}/assets/model_init.npz" "${ANDROID_DIR}/model_init.npz" >/dev/null
adb push "${LOCAL_OUT}/assets/meta.json" "${ANDROID_DIR}/meta.json" >/dev/null

adb shell "dumpsys batterystats --reset" >/dev/null 2>&1 || true

cat <<EOF
Assets have been pushed to:
  ${ANDROID_DIR}

Now open Termux on the phone and run:
  cd ${ANDROID_DIR}
EOF

if [[ "${N_RUNS}" == "1" ]]; then
cat <<EOF
  python android_edge_profile.py --work-dir . --lr ${LR}
EOF
else
cat <<EOF
  for i in \$(seq 1 ${N_RUNS}); do
    python android_edge_profile.py --work-dir . --lr ${LR} --run-id \$i
    sleep 2
  done
EOF
fi

cat <<EOF

After it finishes, run on this PC:
  adb pull ${ANDROID_DIR}/android_edge_output ${LOCAL_OUT}/android_edge_output
  adb shell dumpsys batterystats > ${LOCAL_OUT}/batterystats_after.txt
  adb shell dumpsys battery > ${LOCAL_OUT}/battery_after.txt
EOF

if [[ "${N_RUNS}" != "1" ]]; then
cat <<EOF
  python scripts/supplement/summarize_android_phone_multirun.py --profile-dir ${LOCAL_OUT}/android_edge_output
EOF
fi

cat <<EOF

Local output dir:
  ${LOCAL_OUT}
EOF
