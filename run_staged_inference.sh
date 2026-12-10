#!/bin/bash
# 快捷命令：按层阶段化执行推理证明
# 用法：./run_staged_inference.sh [额外参数]
# 例如： ./run_staged_inference.sh PROOF_DIR=./proof OUTPUT_DIR=./proofs

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/model/zk_run.sh"

if [ ! -f "$RUNNER" ]; then
    echo "[run_staged_inference] 未找到 zk_run.sh (尝试路径: $RUNNER)" >&2
    exit 1
fi

export ACTION=${ACTION:-prove}
export PROOF_TYPE=${PROOF_TYPE:-inference}
export INFERENCE_STAGE_EACH_LAYER=${INFERENCE_STAGE_EACH_LAYER:-true}
export PROXYZK_PERM_DEBUG=${PROXYZK_PERM_DEBUG:-1}
export PROXYZK_VERBOSE=${PROXYZK_VERBOSE:-0}

# 默认保留旧参数设置
exec "$RUNNER" "$@"
