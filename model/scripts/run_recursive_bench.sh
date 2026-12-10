#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "Usage: $0 <params> <artifact_out> <bench_out> <proof1> <proof2> [proof3 ...]"
  exit 1
fi

PARAMS="$1"
ARTIFACT_OUT="$2"
BENCH_OUT="$3"
shift 3

cargo run --features recursive_snark --bin recursive_bench -- \
  --params "$PARAMS" \
  --artifact "$ARTIFACT_OUT" \
  --benchmark-output "$BENCH_OUT" \
  --proof "$@"

echo "benchmark written to: $BENCH_OUT"
