#!/usr/bin/env bash
set -euo pipefail

ICICLE_TAG="${ICICLE_TAG:-v4.0.0}"
PREFIX_DEFAULT="${HOME}/.cache/proxyzk/icicle/${ICICLE_TAG}"
PREFIX="${PREFIX:-$PREFIX_DEFAULT}"
WITH_CUDA=0
WRITE_BASHRC=0

usage() {
  cat <<'EOF'
Install prebuilt ICICLE frontend libraries (no sudo required).

Usage:
  bash model/scripts/install_icicle_frontend.sh [--cuda] [--prefix DIR] [--write-bashrc]

Env:
  ICICLE_TAG=v4.0.0            (default: v4.0.0)
  PREFIX=...                   (overrides --prefix)

Notes:
  - This downloads from GitHub release assets and extracts to ~/.cache/proxyzk/icicle/<tag>/ by default.
  - It prints `export ICICLE_FRONTEND_INSTALL_DIR=...` for Cargo/build.rs to find the libs.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cuda)
      WITH_CUDA=1
      shift
      ;;
    --prefix)
      PREFIX="$2"
      shift 2
      ;;
    --write-bashrc)
      WRITE_BASHRC=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -f /etc/os-release ]]; then
  # shellcheck disable=SC1091
  source /etc/os-release
else
  ID="ubuntu"
  VERSION_ID="20.04"
fi

if [[ "${ID:-}" != "ubuntu" ]]; then
  echo "warning: detected ID='${ID:-unknown}', script currently targets ubuntu release assets" >&2
fi

UBU="ubuntu20"
case "${VERSION_ID:-}" in
  20.04*) UBU="ubuntu20" ;;
  22.04*) UBU="ubuntu22" ;;
  *)
    echo "warning: unknown VERSION_ID='${VERSION_ID:-}', defaulting to ubuntu20 asset" >&2
    UBU="ubuntu20"
    ;;
esac

ASSET="icicle_4_0_0-${UBU}.tar.gz"
if [[ "${WITH_CUDA}" == "1" ]]; then
  # The repo currently publishes cuda122 builds; CUDA 12.x drivers should be compatible.
  ASSET="icicle_4_0_0-${UBU}-cuda122.tar.gz"
fi

URL="https://github.com/ingonyama-zk/icicle/releases/download/${ICICLE_TAG}/${ASSET}"

mkdir -p "${PREFIX}"
TARBALL="${PREFIX}/${ASSET}"

echo "[icicle] tag=${ICICLE_TAG} asset=${ASSET}"
echo "[icicle] download -> ${TARBALL}"
echo "[icicle] url=${URL}"

# Resume-friendly download (progress-bar reduces log spam vs default meter).
# NOTE: Some networks intermittently fail with HTTP/2 TLS teardown (SSL_ERROR_SYSCALL) on GitHub;
# forcing HTTP/1.1 tends to be more stable for large tarballs.
CURL_EXTRA_OPTS=()
if [[ -n "${CURL_OPTS:-}" ]]; then
  # shellcheck disable=SC2206
  CURL_EXTRA_OPTS=(${CURL_OPTS})
fi
curl -L --fail --retry 10 --retry-delay 2 --progress-bar --http1.1 \
  -C - -o "${TARBALL}" "${URL}" "${CURL_EXTRA_OPTS[@]}"

echo "[icicle] extract -> ${PREFIX}"
if ! tar -xzf "${TARBALL}" -C "${PREFIX}"; then
  echo "[icicle] ERROR: failed to extract tarball (file may be truncated/corrupted): ${TARBALL}" >&2
  echo "[icicle] hint: remove it and retry: rm -f \"${TARBALL}\"" >&2
  exit 1
fi

LIB_DIR="$(find "${PREFIX}" -type f -name 'libicicle_device.so' -print -quit | xargs -r dirname || true)"
if [[ -z "${LIB_DIR}" ]]; then
  # fallback: try hashing lib
  LIB_DIR="$(find "${PREFIX}" -type f -name 'libicicle_hash.so' -print -quit | xargs -r dirname || true)"
fi

if [[ -z "${LIB_DIR}" ]]; then
  echo "[icicle] ERROR: cannot find libicicle_device.so/libicicle_hash.so under ${PREFIX}" >&2
  echo "[icicle] hint: list extracted files with: find \"${PREFIX}\" -maxdepth 4 -type f | head" >&2
  exit 1
fi

echo
echo "[icicle] OK: found libs at:"
echo "  ${LIB_DIR}"
echo
echo "export ICICLE_FRONTEND_INSTALL_DIR=\"${LIB_DIR}\""
echo "export PROXYZK_ICICLE_FRONTEND_INSTALL_DIR=\"${LIB_DIR}\""
echo "export ICICLE_BACKEND_INSTALL_DIR=\"${LIB_DIR}/backend\""
echo "export LD_LIBRARY_PATH=\"${LIB_DIR}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}\""

if [[ "${WRITE_BASHRC}" == "1" ]]; then
  BASHRC="${HOME}/.bashrc"
  echo >> "${BASHRC}"
  echo "# proxyzk/icicle (${ICICLE_TAG})" >> "${BASHRC}"
  echo "export ICICLE_FRONTEND_INSTALL_DIR=\"${LIB_DIR}\"" >> "${BASHRC}"
  echo "export PROXYZK_ICICLE_FRONTEND_INSTALL_DIR=\"${LIB_DIR}\"" >> "${BASHRC}"
  echo "export ICICLE_BACKEND_INSTALL_DIR=\"${LIB_DIR}/backend\"" >> "${BASHRC}"
  echo "[icicle] wrote exports to ${BASHRC}"
fi

echo
echo "[icicle] Next:"
echo "  cd model && cargo build --release --features gpu_icicle_fft"
