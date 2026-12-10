#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/chain_gate_vs_ungated_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/summary"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

SEED="${SEED:-0}"
DATASET="${DATASET:-mnist}"
N_CLIENTS="${N_CLIENTS:-4}"
N_ROUNDS="${N_ROUNDS:-30}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"
PRIVATE_MODEL="${PRIVATE_MODEL:-EnhancedZKFriendlyCNN}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-0}"
ATTACK_MODE="${ATTACK_MODE:-forged_submission}"
ATTACK_STRENGTH="${ATTACK_STRENGTH:-5.0}"
ATTACK_RATIOS="${ATTACK_RATIOS:-25,50,75}"

ratio_to_clients() {
  local ratio="$1"
  if [[ "${ratio}" == "0" ]]; then
    printf '[]'
    return
  fi
  local count
  count=$(( (N_CLIENTS * ratio + 99) / 100 ))
  if [[ "${count}" -lt 1 ]]; then
    count=1
  fi
  if [[ "${count}" -gt "${N_CLIENTS}" ]]; then
    count="${N_CLIENTS}"
  fi
  local out="["
  local i
  for ((i=0; i<count; i++)); do
    if [[ "${i}" -gt 0 ]]; then
      out+=","
    fi
    out+="${i}"
  done
  out+="]"
  printf '%s' "${out}"
}

run_direct_chain_case() {
  local name="$1"; shift
  local malicious_clients="$1"; shift
  local malicious_mode="$1"; shift
  local malicious_strength="$1"; shift

  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  local result_dir="${OUT_DIR}/${name}"
  local payload_dir="${OUT_DIR}/payloads_${name}"

  rm -f metrics/summary_seed_${SEED}_client_0.csv \
        metrics/round_metrics_seed_${SEED}_client_0.csv \
        metrics/comm_metrics_seed_${SEED}_client_0.csv 2>/dev/null || true

  log "start direct chain case: ${name}"
  set +e
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${N_CLIENTS}" python run_exp.py \
      --comm_backend chain \
      --job_id "${job_id}" \
      --payload_dir "${payload_dir}" \
      --result_path "${result_dir}" \
      --zk_proof_dir "${result_dir}/proof" \
      --dataset "${DATASET}" \
      --algorithm ProxyFL \
      --partition_type class \
      --private_model_type "${PRIVATE_MODEL}" \
      --proxy_model_type "${PROXY_MODEL}" \
      --optimizer "${OPTIMIZER}" \
      --optimizer_type "${OPTIMIZER_TYPE}" \
      --lr "${LR}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --use_private_SGD "${USE_PRIVATE_SGD}" \
      --n_clients "${N_CLIENTS}" \
      --n_rounds "${N_ROUNDS}" \
      --n_epochs "${N_EPOCHS}" \
      --batch_size "${BATCH_SIZE}" \
      --n_client_data "${N_CLIENT_DATA}" \
      --chain_use_ipfs 0 \
      --encrypt_payloads 0 \
      --chain_require_zk_verify 0 \
      --chain_gradient_timeout 1800 \
      --chain_gradient_poll_interval 0.5 \
      --chain_min_verified_clients 1 \
      --chain_signing_key "${ROOT_DIR}/keys/client_{rank}.key" \
      --chain_require_signature 0 \
      --seed "${SEED}" \
      --verbose 1 \
      --malicious_clients "${malicious_clients}" \
      --malicious_mode "${malicious_mode}" \
      --malicious_strength "${malicious_strength}" \
      --label_flip_prob 0 \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 >"${log_file}" 2>&1
  local rc=$?
  set -e

  cp -f metrics/summary_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_summary.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_round.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_comm.csv" 2>/dev/null || true
  printf '%s' "${job_id}" > "${OUT_DIR}/${name}_job_id.txt"
  echo "${name},${job_id},${rc},${log_file}" >> "${OUT_DIR}/cases.csv"
  log "done direct chain case: ${name} (rc=${rc}, job_id=${job_id})"
  return "${rc}"
}

run_case() {
  local name="$1"; shift
  local malicious_clients="$1"; shift
  local malicious_mode="$1"; shift
  local malicious_strength="$1"; shift
  local chain_require="$1"; shift
  local reject_on_error="$1"; shift
  local agg_verified_only="$1"; shift
  local min_verified="$1"; shift
  local delegate_verify="$1"; shift
  local rust_prove="$1"; shift
  local root_onchain="$1"; shift
  local round_root_only=0
  if [[ "${rust_prove}" == "1" && "${root_onchain}" == "1" ]]; then
    round_root_only=1
  fi

  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"

  rm -f metrics/summary_seed_${SEED}_client_0.csv \
        metrics/round_metrics_seed_${SEED}_client_0.csv \
        metrics/comm_metrics_seed_${SEED}_client_0.csv 2>/dev/null || true

  log "start case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${DATASET}" \
    N_CLIENTS="${N_CLIENTS}" \
    N_ROUNDS="${N_ROUNDS}" \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
    N_CLIENT_DATA="${N_CLIENT_DATA}" \
    PARTITION_TYPE=class \
    ALGORITHM=ProxyFL \
    PRIVATE_MODEL="${PRIVATE_MODEL}" \
    PROXY_MODEL="${PROXY_MODEL}" \
    OPTIMIZER="${OPTIMIZER}" \
    OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" \
    LR="${LR}" \
    USE_PRIVATE_SGD="${USE_PRIVATE_SGD}" \
    DML_WEIGHT="${DML_WEIGHT}" \
    MAJOR_PERCENT="${MAJOR_PERCENT}" \
    SEED="${SEED}" \
    VERBOSE=1 \
    MALICIOUS_CLIENTS="${malicious_clients}" \
    MALICIOUS_MODE="${malicious_mode}" \
    MALICIOUS_STRENGTH="${malicious_strength}" \
    LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all \
    MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY="${chain_require}" \
    REJECT_ROUND_ON_ERROR="${reject_on_error}" \
    AGGREGATE_VERIFIED_ONLY="${agg_verified_only}" \
    CHAIN_MIN_VERIFIED_CLIENTS="${min_verified}" \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=0 \
    DELEGATE_VERIFY_PROOF="${delegate_verify}" \
    RUST_PROVE_VERIFY_EACH_ROUND="${rust_prove}" \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_PROOF_TYPE=training \
    RUST_K=18 \
    RUST_K_MAX=18 \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY="${round_root_only}" \
    RUST_ROUND_ROOT_K=17 \
    RUST_ROUND_ROOT_K_MAX=22 \
    CHAIN_VERIFY_ROOT_ONCHAIN="${root_onchain}" \
    CHAIN_REQUIRE_ROOT_ONCHAIN="${root_onchain}" \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_GRADIENT_TIMEOUT=1800 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e

  cp -f metrics/summary_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_summary.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_round.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_comm.csv" 2>/dev/null || true
  printf '%s' "${job_id}" > "${OUT_DIR}/${name}_job_id.txt"
  echo "${name},${job_id},${rc},${log_file}" >> "${OUT_DIR}/cases.csv"
  log "done case: ${name} (rc=${rc}, job_id=${job_id})"
  return "${rc}"
}

echo "name,job_id,rc,log_file" > "${OUT_DIR}/cases.csv"

run_direct_chain_case clean_chain "[]" none 0.0

IFS=',' read -r -a ratio_list <<< "${ATTACK_RATIOS}"
for ratio in "${ratio_list[@]}"; do
  ratio="$(echo "${ratio}" | xargs)"
  [[ -z "${ratio}" ]] && continue
  clients="$(ratio_to_clients "${ratio}")"
  run_direct_chain_case "attack_ungated_r${ratio}_chain" "${clients}" "${ATTACK_MODE}" "${ATTACK_STRENGTH}"
  run_case "attack_gated_r${ratio}_chain" "${clients}" "${ATTACK_MODE}" "${ATTACK_STRENGTH}" 1 0 1 1 1 1 1
done

python - <<'PY' "${OUT_DIR}"
import csv, json, re, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
case_names = []
with (out_dir / "cases.csv").open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        case_names.append(row["name"])

def read_summary(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return next(r for r in rows if r["client"] == "ALL")

def avg_round_latency(log_path: Path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    vals = [float(x) for x in re.findall(r"\[Round \d+\] 完成，耗时: ([0-9.]+)s", txt)]
    return (sum(vals) / len(vals)) if vals else None

def avg_agg_latency(path: Path):
    if not path.exists():
        return None
    vals = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                vals.append(float(row.get("comm_time_sec", "")))
            except Exception:
                pass
    return (sum(vals) / len(vals)) if vals else None

rows = []
clean_final = None
for name in case_names:
    summary_row = read_summary(out_dir / f"{name}_summary.csv")
    final_proxy = float(summary_row["final_proxy_acc"]) * 100.0
    best_proxy = float(summary_row["best_proxy_acc"]) * 100.0
    job_id = (out_dir / f"{name}_job_id.txt").read_text(encoding="utf-8").strip()
    train_log = Path("results/chain_agg_verify") / job_id / "train_stderr.log"
    if not train_log.exists():
        train_log = out_dir / "logs" / f"{name}.log"
    if clean_final is None:
        clean_final = final_proxy
    mode = "clean"
    ratio = "0%"
    if "_ungated_" in name:
        mode = "ungated"
    elif "_gated_" in name:
        mode = "gated"
    m = re.search(r"_r(\d+)_", name)
    if m:
        ratio = f"{m.group(1)}%"
    rows.append({
        "case": name,
        "mode": mode,
        "malicious_ratio": ratio,
        "final_proxy_acc_pct": round(final_proxy, 2),
        "best_proxy_acc_pct": round(best_proxy, 2),
        "acc_drop_vs_clean_pp": round(clean_final - final_proxy, 2),
        "avg_round_latency_s": round(avg_round_latency(train_log) or 0.0, 2),
        "avg_aggregation_latency_s": round(avg_agg_latency(out_dir / f"{name}_comm.csv") or 0.0, 4),
    })

with (out_dir / "summary" / "table_chain_gate_vs_ungated.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

with (out_dir / "summary" / "tables.md").open("w", encoding="utf-8") as f:
    cols = list(rows[0].keys())
    f.write("## Chain gated vs ungated forged-update accuracy (30 rounds)\n\n")
    f.write("| " + " | ".join(cols) + " |\n")
    f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
    for row in rows:
        f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")

print(json.dumps(rows, ensure_ascii=False, indent=2))
PY

log "completed: ${OUT_DIR}"
