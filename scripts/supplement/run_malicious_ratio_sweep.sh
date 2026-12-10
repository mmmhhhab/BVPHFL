#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

# ------------------------------
# Config (override via env)
# ------------------------------
DATASET="${DATASET:-fed_iot_activity_4c}"
N_CLIENTS="${N_CLIENTS:-4}"
N_ROUNDS="${N_ROUNDS:-30}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
N_CLIENT_DATA="${N_CLIENT_DATA:-800}"
SEED="${SEED:-0}"

PRIVATE_MODEL="${PRIVATE_MODEL:-cnn1}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"

# e.g. "0,0.25,0.5,0.75"
RATIOS="${RATIOS:-0,0.25,0.5,0.75}"
ATTACK_MODE="${ATTACK_MODE:-forged_submission}"
ATTACK_STRENGTH="${ATTACK_STRENGTH:-0.05}"

# gate/strictness controls (default = strict gated)
CHAIN_REQUIRE_ZK_VERIFY="${CHAIN_REQUIRE_ZK_VERIFY:-1}"
REJECT_ROUND_ON_ERROR="${REJECT_ROUND_ON_ERROR:-1}"
AGGREGATE_VERIFIED_ONLY="${AGGREGATE_VERIFIED_ONLY:-1}"
CHAIN_MIN_VERIFIED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS:-1}"
DELEGATE_STRICT="${DELEGATE_STRICT:-1}"
CHAIN_SIGNING_KEY="${CHAIN_SIGNING_KEY:-${ROOT_DIR}/keys/client___RANK__.key}"
CHAIN_SIGNING_KEY="${CHAIN_SIGNING_KEY//__RANK__/\{rank\}}"
CHAIN_REQUIRE_SIGNATURE="${CHAIN_REQUIRE_SIGNATURE:-1}"
DELEGATE_REQUIRE_GRADIENT_HASH="${DELEGATE_REQUIRE_GRADIENT_HASH:-1}"

# prove/delegate controls (可覆盖)
RUST_PROVE_VERIFY_EACH_ROUND="${RUST_PROVE_VERIFY_EACH_ROUND:-1}"
RUST_VERIFY_EACH_ROUND="${RUST_VERIFY_EACH_ROUND:-0}"
RUST_POST_TRAIN_PROVE_VERIFY="${RUST_POST_TRAIN_PROVE_VERIFY:-0}"
RUST_K="${RUST_K:-18}"
RUST_K_MAX="${RUST_K_MAX:-18}"
VERIFY_STRICT_VK_HASH="${VERIFY_STRICT_VK_HASH:-0}"
DELEGATE_VERIFY_PROOF="${DELEGATE_VERIFY_PROOF:-1}"
ONCHAIN_WRITE_RESULT="${ONCHAIN_WRITE_RESULT:-0}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/supplement_security/ratio_sweep_${TS}"
mkdir -p "${OUT_DIR}"
echo "${OUT_DIR}" > /tmp/supp_ratio_last_dir.txt

log(){ echo "[$(date '+%F %T')] $*"; }

# prepare dataset if missing
if [[ ! -f "datasets/${DATASET}/manifest.json" ]]; then
  if [[ "${DATASET}" == fed_uci_har_* || "${DATASET}" == "fed_iot_activity_4c" ]]; then
    python scripts/federated_datasets/prepare_fed_uci_har.py --out-name "${DATASET}" --n-clients "${N_CLIENTS}" --seed "${SEED}" --clean
  else
    echo "[ERROR] missing dataset manifest: datasets/${DATASET}/manifest.json"
    exit 2
  fi
fi

python - "${RATIOS}" <<'PY' > "${OUT_DIR}/ratios.txt"
import sys
vals=[x.strip() for x in sys.argv[1].split(",") if x.strip()]
for x in vals:
    float(x)
print("\n".join(vals))
PY

echo "ratio,case_name,job_id,rc,malicious_clients,malicious_count" > "${OUT_DIR}/cases.csv"

while IFS= read -r ratio; do
  [[ -z "${ratio}" ]] && continue
  mal_count="$(python - "${N_CLIENTS}" "${ratio}" <<'PY'
import math,sys
n=int(sys.argv[1]); r=float(sys.argv[2])
c=int(round(n*r))
if r>0 and c<=0: c=1
c=max(0,min(n,c))
print(c)
PY
)"
  mal_clients="$(python - "${mal_count}" <<'PY'
import json,sys
c=int(sys.argv[1])
print(json.dumps(list(range(c))))
PY
)"

  case_name="ratio_${ratio//./p}"
  job_id="sec_ratio_${case_name}_${TS}"
  case_dir="${OUT_DIR}/${case_name}"
  mkdir -p "${case_dir}"

  mode="none"
  strength="0.0"
  if [[ "${mal_count}" -gt 0 ]]; then
    mode="${ATTACK_MODE}"
    strength="${ATTACK_STRENGTH}"
  fi

  log "start case=${case_name} ratio=${ratio} mal_count=${mal_count} mode=${mode} gate_verify=${CHAIN_REQUIRE_ZK_VERIFY} agg_verified_only=${AGGREGATE_VERIFIED_ONLY}"
  rm -f "metrics/summary_seed_${SEED}_client_0.csv" \
        "metrics/round_metrics_seed_${SEED}_client_0.csv" \
        "metrics/comm_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
  set +e
  env JOB_ID="${job_id}" DATASET="${DATASET}" N_CLIENTS="${N_CLIENTS}" N_ROUNDS="${N_ROUNDS}" N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" N_CLIENT_DATA="${N_CLIENT_DATA}" PRIVATE_MODEL="${PRIVATE_MODEL}" PROXY_MODEL="${PROXY_MODEL}" \
    OPTIMIZER="${OPTIMIZER}" OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" LR="${LR}" DML_WEIGHT="${DML_WEIGHT}" MAJOR_PERCENT="${MAJOR_PERCENT}" \
    MALICIOUS_CLIENTS="${mal_clients}" MALICIOUS_MODE="${mode}" MALICIOUS_STRENGTH="${strength}" LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY="${CHAIN_REQUIRE_ZK_VERIFY}" REJECT_ROUND_ON_ERROR="${REJECT_ROUND_ON_ERROR}" AGGREGATE_VERIFIED_ONLY="${AGGREGATE_VERIFIED_ONLY}" \
    CHAIN_MIN_VERIFIED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS}" DELEGATE_STRICT="${DELEGATE_STRICT}" \
    CHAIN_SIGNING_KEY="${CHAIN_SIGNING_KEY}" CHAIN_REQUIRE_SIGNATURE="${CHAIN_REQUIRE_SIGNATURE}" DELEGATE_REQUIRE_GRADIENT_HASH="${DELEGATE_REQUIRE_GRADIENT_HASH}" \
    RUST_PROVE_VERIFY_EACH_ROUND="${RUST_PROVE_VERIFY_EACH_ROUND}" RUST_VERIFY_EACH_ROUND="${RUST_VERIFY_EACH_ROUND}" RUST_POST_TRAIN_PROVE_VERIFY="${RUST_POST_TRAIN_PROVE_VERIFY}" \
    RUST_K="${RUST_K}" RUST_K_MAX="${RUST_K_MAX}" VERIFY_STRICT_VK_HASH="${VERIFY_STRICT_VK_HASH}" ONCHAIN_WRITE_RESULT="${ONCHAIN_WRITE_RESULT}" \
    DELEGATE_VERIFY_PROOF="${DELEGATE_VERIFY_PROOF}" \
    bash run_chain_agg_verify.sh < /dev/null > "${case_dir}/run.log" 2>&1
  rc=$?
  set -e

  cp -f metrics/summary_seed_${SEED}_client_0.csv "${case_dir}/summary_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${case_dir}/round_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${case_dir}/comm_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true

  receipts="chain_payloads/${job_id}/verify_receipts_${job_id}.json"
  train_stderr="results/chain_agg_verify/${job_id}/train_stderr.log"
  summary_csv="${case_dir}/summary_seed_${SEED}_client_0.csv"
  round_csv="${case_dir}/round_metrics_seed_${SEED}_client_0.csv"
  comm_csv="${case_dir}/comm_metrics_seed_${SEED}_client_0.csv"
  out_json="${case_dir}/metrics.json"
  python scripts/supplement/summarize_attack_case.py \
    --job-id "${job_id}" \
    --receipts "${receipts}" \
    --train-stderr "${train_stderr}" \
    --summary-csv "${summary_csv}" \
    --round-csv "${round_csv}" \
    --comm-csv "${comm_csv}" \
    --malicious-clients "${mal_clients}" \
    --out-json "${out_json}" > "${case_dir}/metrics_stdout.json" 2>&1 || true

  echo "${ratio},${case_name},${job_id},${rc},\"${mal_clients}\",${mal_count}" >> "${OUT_DIR}/cases.csv"
  log "done case=${case_name} rc=${rc}"
done < "${OUT_DIR}/ratios.txt"

python - "${OUT_DIR}" <<'PY'
import csv, json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
cases_csv = out_dir / "cases.csv"
rows = list(csv.DictReader(cases_csv.open("r", encoding="utf-8")))

table = []
baseline = None
for r in rows:
    ratio = float(r["ratio"])
    case_name = r.get("case_name", f"ratio_{str(ratio).replace('.', 'p')}")
    metrics_path = out_dir / case_name / "metrics.json"
    m = {}
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
    row = {
        "ratio": ratio,
        "job_id": r["job_id"],
        "rc": int(r["rc"]),
        "malicious_clients": r["malicious_clients"],
        "total_malicious_updates": m.get("total_malicious_updates"),
        "rejected_malicious_updates": m.get("rejected_malicious_updates"),
        "false_accept_rate": m.get("false_accept_rate"),
        "false_reject_rate": m.get("false_reject_rate"),
        "final_test_accuracy": m.get("final_test_accuracy"),
        "convergence_round_90pct_final": m.get("convergence_round_90pct_final"),
        "avg_round_latency_s": m.get("avg_round_latency_s"),
        "avg_aggregation_latency_s": m.get("avg_aggregation_latency_s"),
    }
    if ratio == 0.0:
        baseline = row
    table.append(row)

if baseline:
    b_acc = baseline.get("final_test_accuracy")
    b_conv = baseline.get("convergence_round_90pct_final")
    b_lat = baseline.get("avg_round_latency_s")
    for row in table:
        acc = row.get("final_test_accuracy")
        conv = row.get("convergence_round_90pct_final")
        lat = row.get("avg_round_latency_s")
        row["final_acc_drop_vs_clean"] = (b_acc - acc) if (b_acc is not None and acc is not None) else None
        row["conv_round_delta_vs_clean"] = (conv - b_conv) if (conv is not None and b_conv is not None) else None
        row["round_latency_delta_s_vs_clean"] = (lat - b_lat) if (lat is not None and b_lat is not None) else None
else:
    for row in table:
        row["final_acc_drop_vs_clean"] = None
        row["conv_round_delta_vs_clean"] = None
        row["round_latency_delta_s_vs_clean"] = None

out_csv = out_dir / "ratio_sweep_metrics.csv"
fields = [
    "ratio","job_id","rc","malicious_clients",
    "total_malicious_updates","rejected_malicious_updates",
    "false_accept_rate","false_reject_rate",
    "final_test_accuracy","final_acc_drop_vs_clean",
    "convergence_round_90pct_final","conv_round_delta_vs_clean",
    "avg_round_latency_s","round_latency_delta_s_vs_clean",
    "avg_aggregation_latency_s",
]
with out_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for row in table:
        w.writerow(row)

print(f"[ok] {out_csv}")
for row in table:
    print(row)
PY

log "ratio sweep completed: ${OUT_DIR}"
