#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

OUT_DIR="${OUT_DIR:-results/android_env_$(date +%Y%m%d_%H%M%S)}"
ANDROID_DIR="${ANDROID_DIR:-/sdcard/Download/zkhfl_android}"
mkdir -p "${OUT_DIR}"

adb wait-for-device
adb devices -l > "${OUT_DIR}/adb_devices.txt"
adb shell getprop > "${OUT_DIR}/getprop.txt"
adb shell cat /proc/cpuinfo > "${OUT_DIR}/cpuinfo.txt"
adb shell cat /proc/meminfo > "${OUT_DIR}/meminfo.txt"
adb shell dumpsys battery > "${OUT_DIR}/battery.txt" || true
adb shell settings get global airplane_mode_on > "${OUT_DIR}/airplane_mode.txt" || true
adb shell settings get global low_power > "${OUT_DIR}/battery_saver.txt" || true
adb shell settings get system accelerometer_rotation > "${OUT_DIR}/rotation.txt" || true

cat > "${OUT_DIR}/termux_env_collect.sh" <<'EOF'
set -e
cd /sdcard/Download/zkhfl_android
python - <<'PY'
import json, platform, sys
payload = {
  'python_version': sys.version,
  'python_impl': platform.python_implementation(),
}
try:
    import numpy as np
    payload['numpy_version'] = np.__version__
except Exception as e:
    payload['numpy_version'] = f'unavailable: {e}'
try:
    import os
    payload['termux_version_env'] = os.environ.get('TERMUX_VERSION')
except Exception:
    pass
open('termux_runtime_env.json', 'w', encoding='utf-8').write(json.dumps(payload, indent=2, ensure_ascii=False))
PY
EOF

adb push "${OUT_DIR}/termux_env_collect.sh" "${ANDROID_DIR}/termux_env_collect.sh" >/dev/null

cat <<EOF
Android base environment collected into:
  ${OUT_DIR}

Now open Termux on the phone and run:
  cd ${ANDROID_DIR}
  sh termux_env_collect.sh

After that, run on this PC:
  adb pull ${ANDROID_DIR}/termux_runtime_env.json ${OUT_DIR}/termux_runtime_env.json
EOF
