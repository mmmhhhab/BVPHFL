#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

python scripts/chain_delegate_e2e_regression.py \
  --n-clients 2 \
  --n-rounds 1 \
  --n-epochs 1 \
  --batch-size 8 \
  --n-client-data 32 \
  --dataset mnist \
  --private-model mlp \
  --proxy-model mlp \
  --timeout 300 \
  --keep-artifacts \
  "$@"
