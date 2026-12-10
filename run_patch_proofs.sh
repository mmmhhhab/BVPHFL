#!/usr/bin/env bash
set -euo pipefail
if [ $# -lt 1 ]; then
  echo "Usage: $0 <patch_index.json> [additional zk_run args...]" >&2
  exit 1
fi
PATCH_INDEX="$1"
shift || true
if [ ! -f "$PATCH_INDEX" ]; then
  echo "Patch index not found: $PATCH_INDEX" >&2
  exit 1
fi
PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
BASE_DIR="$(cd "$(dirname "$PATCH_INDEX")" && pwd)"
PATCH_JSON="$(basename "$PATCH_INDEX")"
BOOL_YES_RE='^(1|true|yes|on)$'
readarray -t PATCH_ROWS < <(python3 - "$PATCH_INDEX" <<'PY'
import json, sys
from pathlib import Path
idx_path = Path(sys.argv[1])
with idx_path.open('r', encoding='utf-8') as handle:
    data = json.load(handle)
client = int(data.get('client', 0))
round_idx = int(data.get('round', 0))
patches = data.get('patches') or []
print(f"{client}|{round_idx}")
for entry in patches:
    idx = entry.get('index')
    row = entry.get('row')
    col = entry.get('col')
    onnx_name = entry.get('onnx')
    witness_name = entry.get('witness')
    region = entry.get('region', [])
    print(f"{idx}|{row}|{col}|{onnx_name}|{witness_name}|{';'.join(str(v) for v in region)}")
PY
"$PATCH_INDEX")
if [ ${#PATCH_ROWS[@]} -lt 1 ]; then
  echo "Patch index file is malformed: $PATCH_INDEX" >&2
  exit 1
fi
IFS='|' read -r CLIENT ROUND <<<"${PATCH_ROWS[0]}"
if ! [[ "$CLIENT" =~ ^[0-9]+$ && "$ROUND" =~ ^[0-9]+$ ]]; then
  echo "Invalid client/round metadata in $PATCH_INDEX" >&2
  exit 1
fi
PATCH_METADATA=("${PATCH_ROWS[@]:1}")
if [ ${#PATCH_METADATA[@]} -eq 0 ]; then
  echo "No patch entries found in $PATCH_INDEX" >&2
  exit 1
fi
WORK_ROOT="${BASE_DIR}/patch_work"
PROOF_ROOT="${BASE_DIR}/patch_proofs"
mkdir -p "$WORK_ROOT" "$PROOF_ROOT"
log() { printf '[patch-proof] %s\n' "$*"; }
env_bool_enabled() {
  local raw="${1:-}"
  raw="${raw,,}"
  [[ "$raw" =~ ^(1|true|yes|on|auto)$ ]]
}
REGEN_PATCH_WITNESS="${PROXYZK_REGEN_PATCH_WITNESS:-1}"
: "${PROXYZK_ENABLE_CHUNK_LAYERS:=1}"
: "${PROXYZK_AUTO_CONV_CHUNK:=1}"
: "${PROXYZK_AUTO_CONV_CHUNK_TARGET:=512}"
: "${PROXYZK_CONV_CHUNK_HINT:=512}"
export PROXYZK_ENABLE_CHUNK_LAYERS PROXYZK_AUTO_CONV_CHUNK PROXYZK_AUTO_CONV_CHUNK_TARGET PROXYZK_CONV_CHUNK_HINT
PYTHON_BIN="${PYTHON_BIN:-python3}"
ONNX_WITNESS_SCRIPT="$PROJECT_ROOT/onnx_witness_generator.py"
WITNESS_MODE="${PROXYZK_WITNESS_MODE:-proxyzk}"
should_aggregate() {
  local flag="${AGGREGATE_PATCH_OUTPUTS:-1}"
  flag="${flag,,}"
  if [[ $flag =~ $BOOL_YES_RE ]]; then
    return 0
  fi
  return 1
}
for entry in "${PATCH_METADATA[@]}"; do
  IFS='|' read -r P_INDEX P_ROW P_COL P_ONNX P_WITNESS P_REGION <<<"$entry"
  TAG="patch$(printf '%03d' "$P_INDEX")_r$(printf '%03d' "$P_ROW")_c$(printf '%03d' "$P_COL")"
  WORK_DIR="$WORK_ROOT/$TAG"
  OUT_DIR="$PROOF_ROOT/$TAG"
  rm -rf "$WORK_DIR" "$OUT_DIR"
  mkdir -p "$WORK_DIR" "$OUT_DIR"
  copy_patterns=(\
    "round_${ROUND}_client_${CLIENT}_*.json" \
    "round_${ROUND}_client_${CLIENT}_*.bin" \
    "input_client${CLIENT}_round${ROUND}.json" \
    "calibration_client${CLIENT}_round${ROUND}.json" \
    "teacher_logits_client${CLIENT}_round${ROUND}.json" \
    "dp_noise_client${CLIENT}_round${ROUND}.json" \
    "noisy_logits_client${CLIENT}_round${ROUND}.json" \
    "gradients_client${CLIENT}_round${ROUND}.json" \
    "weights_old_client${CLIENT}_round${ROUND}.json" \
    "weights_new_client${CLIENT}_round${ROUND}.json" \
    "training_witness_client${CLIENT}_round${ROUND}.json" \
    "quant_meta_client${CLIENT}_round${ROUND}.json"
  )
  shopt -s nullglob
  for pattern in "${copy_patterns[@]}"; do
    for src in "$BASE_DIR"/$pattern; do
      [ -e "$src" ] || continue
      cp "$src" "$WORK_DIR/"
    done
  done
  shopt -u nullglob
  if [ ! -f "$BASE_DIR/$P_ONNX" ] || [ ! -f "$BASE_DIR/$P_WITNESS" ]; then
    echo "Missing patch artifacts for $TAG" >&2
    exit 1
  fi
  cp "$BASE_DIR/$P_ONNX" "$WORK_DIR/model_client${CLIENT}_round${ROUND}.onnx"
  cp "$BASE_DIR/$P_WITNESS" "$WORK_DIR/inference_client${CLIENT}_round${ROUND}.json"
  if env_bool_enabled "$REGEN_PATCH_WITNESS" && [ -f "$ONNX_WITNESS_SCRIPT" ]; then
    PATCH_INPUT="$WORK_DIR/input_client${CLIENT}_round${ROUND}.json"
    if [ -f "$PATCH_INPUT" ]; then
      log "Regenerating witness for $TAG via onnx_witness_generator.py"
      (
        cd "$PROJECT_ROOT" && \
        PROXYZK_WITNESS_MODE="$WITNESS_MODE" \
        PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}" \
        "$PYTHON_BIN" "$ONNX_WITNESS_SCRIPT" \
          --onnx "$WORK_DIR/model_client${CLIENT}_round${ROUND}.onnx" \
          --input "$PATCH_INPUT" \
          --output "$WORK_DIR/inference_client${CLIENT}_round${ROUND}.json" \
          --log-level "${PROXYZK_WITNESS_LOG_LEVEL:-WARNING}"
      ) || log "Witness regeneration for $TAG failed, keep existing file"
    else
      log "Patch input $PATCH_INPUT missing, skip witness regeneration"
    fi
  fi
  log "Running proof for $TAG (client=${CLIENT}, round=${ROUND})"
  (cd "$PROJECT_ROOT" && PROOF_DIR="$WORK_DIR" OUTPUT_DIR="$OUT_DIR" bash model/zk_run.sh ACTION=prove PROOF_TYPE=inference "$@")
  log "Finished $TAG → proofs stored in $OUT_DIR"
  if ls "$OUT_DIR"/*.proof >/dev/null 2>&1; then
    cp "$OUT_DIR"/*.proof "$PROOF_ROOT/${TAG}.proof"
  fi
  if [ -n "$P_REGION" ]; then
    echo "$P_REGION" > "$OUT_DIR/region.txt"
  fi
  cp "$WORK_DIR"/inference_client${CLIENT}_round${ROUND}.json "$OUT_DIR/"
  cp "$WORK_DIR"/model_client${CLIENT}_round${ROUND}.onnx "$OUT_DIR/"
  cp "$WORK_DIR"/inference_client${CLIENT}_round${ROUND}.json "$BASE_DIR/$P_WITNESS"
  cp "$WORK_DIR"/model_client${CLIENT}_round${ROUND}.onnx "$BASE_DIR/$P_ONNX"
  log "Artifacts for $TAG copied to $OUT_DIR (and refreshed base patch files)"
  rm -rf "$WORK_DIR"
 done
 log "All patches processed. Consolidated proofs located under $PROOF_ROOT"

if should_aggregate; then
  AGG_SCRIPT="$PROJECT_ROOT/scripts/aggregate_patch_outputs.py"
  if [ -x "$AGG_SCRIPT" ] || [ -f "$AGG_SCRIPT" ]; then
    AGG_BASE_DIR="${AGGREGATE_BASE_DIR:-$BASE_DIR}"
    AGG_OUTPUT="${AGGREGATE_OUTPUT_PATH:-$PROOF_ROOT/patch_aggregate.json}"
    log "Aggregating patch outputs (base_dir=$AGG_BASE_DIR)"
    python3 "$AGG_SCRIPT" "$PATCH_INDEX" --base-dir "$AGG_BASE_DIR" --output "$AGG_OUTPUT"
    log "Aggregate Poseidon hash saved to $AGG_OUTPUT"
  else
    log "aggregate_patch_outputs.py 缺失，跳过聚合"
  fi
fi
