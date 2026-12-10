#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/chain_scalability_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/summary"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

SEED="${SEED:-0}"
DATASET="${DATASET:-mnist}"
CLIENT_LIST="${CLIENT_LIST:-4,16,50}"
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

run_direct_chain_case() {
  local name="$1"; shift
  local n_clients="$1"; shift

  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  local result_dir="${OUT_DIR}/${name}"
  local payload_dir="${OUT_DIR}/payloads_${name}"

  rm -f metrics/summary_seed_${SEED}_client_0.csv \
        metrics/round_metrics_seed_${SEED}_client_0.csv \
        metrics/comm_metrics_seed_${SEED}_client_0.csv 2>/dev/null || true

  log "start scalability case: ${name} (${n_clients} clients)"
  set +e
  mpiexec --oversubscribe \
    --mca pml ob1 \
    --mca btl self,vader \
    --mca btl_vader_single_copy_mechanism none \
    --mca oob_tcp_if_include lo \
    --mca btl_tcp_if_include lo \
    -n "${n_clients}" python run_exp.py \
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
      --n_clients "${n_clients}" \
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
      --malicious_clients "[]" \
      --malicious_mode none \
      --malicious_strength 0.0 \
      --label_flip_prob 0 \
      --malicious_rounds_mode all \
      --malicious_rounds_ratio 1.0 >"${log_file}" 2>&1
  local rc=$?
  set -e

  cp -f metrics/summary_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_summary.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_round.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${OUT_DIR}/${name}_comm.csv" 2>/dev/null || true
  printf '%s' "${job_id}" > "${OUT_DIR}/${name}_job_id.txt"
  echo "${name},${n_clients},${job_id},${rc},${log_file}" >> "${OUT_DIR}/cases.csv"
  log "done scalability case: ${name} (rc=${rc}, job_id=${job_id})"
  return "${rc}"
}

echo "name,n_clients,job_id,rc,log_file" > "${OUT_DIR}/cases.csv"

IFS=',' read -r -a client_list <<< "${CLIENT_LIST}"
for n_clients in "${client_list[@]}"; do
  n_clients="$(echo "${n_clients}" | xargs)"
  [[ -z "${n_clients}" ]] && continue
  run_direct_chain_case "scale_${n_clients}c_30r" "${n_clients}"
done

python - <<'PY' "${OUT_DIR}"
import csv, json, re, sys
from pathlib import Path

out_dir = Path(sys.argv[1])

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
with (out_dir / "cases.csv").open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        name = row["name"]
        n_clients = int(row["n_clients"])
        summary_row = read_summary(out_dir / f"{name}_summary.csv")
        final_proxy = float(summary_row["final_proxy_acc"]) * 100.0
        best_proxy = float(summary_row["best_proxy_acc"]) * 100.0
        rows.append({
            "case": name,
            "clients": n_clients,
            "final_proxy_acc_pct": round(final_proxy, 2),
            "best_proxy_acc_pct": round(best_proxy, 2),
            "avg_round_latency_s": round(avg_round_latency(out_dir / "logs" / f"{name}.log") or 0.0, 2),
            "avg_aggregation_latency_s": round(avg_agg_latency(out_dir / f"{name}_comm.csv") or 0.0, 4),
        })

rows.sort(key=lambda x: x["clients"])
with (out_dir / "summary" / "table_chain_scalability.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

with (out_dir / "summary" / "tables.md").open("w", encoding="utf-8") as f:
    cols = list(rows[0].keys())
    f.write("## Chain scalability (clean, no verification, 30 rounds)\n\n")
    f.write("| " + " | ".join(cols) + " |\n")
    f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
    for row in rows:
        f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")

print(json.dumps(rows, ensure_ascii=False, indent=2))
PY

log "completed: ${OUT_DIR}"
