#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${SCRIPT_DIR}"
TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target}"

# 尝试从 rustc 参数中解析 --out-dir，确保临时文件与最终产物位于同一目录
OUT_DIR_ARG=""
EXPECT_OUT_DIR_PATH=0
for arg in "$@"; do
    if [ "$EXPECT_OUT_DIR_PATH" -eq 1 ]; then
        OUT_DIR_ARG="$arg"
        break
    fi
    case "$arg" in
        --out-dir)
            EXPECT_OUT_DIR_PATH=1
            ;;
        --out-dir=*)
            OUT_DIR_ARG="${arg#--out-dir=}"
            break
            ;;
    esac
done

if [ -z "$OUT_DIR_ARG" ]; then
    OUT_DIR_ARG="$TARGET_DIR"
fi

DEFAULT_TMP="${OUT_DIR_ARG%/}"
TMP_ROOT="${RUSTC_TMPDIR:-$DEFAULT_TMP}"

mkdir -p "$OUT_DIR_ARG" "$TMP_ROOT"

export TMPDIR="$TMP_ROOT"
export TMP="$TMP_ROOT"
export TEMP="$TMP_ROOT"

compiler="$1"
shift
exec "$compiler" "$@"
