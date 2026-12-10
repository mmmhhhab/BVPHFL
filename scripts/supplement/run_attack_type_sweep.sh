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

# fixed malicious set for all attack cases (except clean)
MAL_CLIENTS="${MAL_CLIENTS:-[0]}"

# chain/onchain switches (可由环境变量覆盖)
CHAIN_USE_IPFS="${CHAIN_USE_IPFS:-0}"
ENCRYPT_PAYLOADS="${ENCRYPT_PAYLOADS:-0}"
CHAIN_REQUIRE_ZK_VERIFY="${CHAIN_REQUIRE_ZK_VERIFY:-1}"
REJECT_ROUND_ON_ERROR="${REJECT_ROUND_ON_ERROR:-1}"
AGGREGATE_VERIFIED_ONLY="${AGGREGATE_VERIFIED_ONLY:-1}"
CHAIN_MIN_VERIFIED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS:-1}"
DELEGATE_STRICT="${DELEGATE_STRICT:-0}"
RUST_PROVE_VERIFY_EACH_ROUND="${RUST_PROVE_VERIFY_EACH_ROUND:-1}"
RUST_VERIFY_EACH_ROUND="${RUST_VERIFY_EACH_ROUND:-0}"
RUST_POST_TRAIN_PROVE_VERIFY="${RUST_POST_TRAIN_PROVE_VERIFY:-0}"
RUST_K="${RUST_K:-18}"
RUST_K_MAX="${RUST_K_MAX:-18}"
VERIFY_STRICT_VK_HASH="${VERIFY_STRICT_VK_HASH:-0}"
ONCHAIN_WRITE_RESULT="${ONCHAIN_WRITE_RESULT:-0}"
CHAIN_NETWORK="${CHAIN_NETWORK:-localhost}"
MAILBOX_ADDRESS="${MAILBOX_ADDRESS:-}"
DEPLOY_MAILBOX_IF_MISSING="${DEPLOY_MAILBOX_IF_MISSING:-1}"

# attack list:
#   clean,tampered,forged,stale,malformed,poisoned
ATTACKS="${ATTACKS:-clean,tampered,forged,stale,malformed,poisoned}"

TS="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="results/supplement_security/attack_type_sweep_${TS}"
mkdir -p "${OUT_DIR}"
echo "${OUT_DIR}" > /tmp/supp_attack_type_last_dir.txt

log(){ echo "[$(date '+%F %T')] $*"; }

if [[ ! -f "datasets/${DATASET}/manifest.json" ]]; then
  if [[ "${DATASET}" == fed_uci_har_* || "${DATASET}" == "fed_iot_activity_4c" ]]; then
    python scripts/federated_datasets/prepare_fed_uci_har.py --out-name "${DATASET}" --n-clients "${N_CLIENTS}" --seed "${SEED}" --clean
  else
    echo "[ERROR] missing dataset manifest: datasets/${DATASET}/manifest.json"
    exit 2
  fi
fi

python - "${ATTACKS}" <<'PY' > "${OUT_DIR}/attacks.txt"
import sys
vals=[x.strip() for x in sys.argv[1].split(",") if x.strip()]
if not vals:
    raise SystemExit("empty ATTACKS")
print("\n".join(vals))
PY

echo "attack,mode,strength,job_id,rc,malicious_clients" > "${OUT_DIR}/cases.csv"

run_one() {
  local attack="$1"
  local mode="$2"
  local strength="$3"
  local mal_clients="$4"

  local job_id="sec_attack_${attack}_${TS}"
  local case_dir="${OUT_DIR}/${attack}"
  mkdir -p "${case_dir}"

  log "start attack=${attack} mode=${mode} strength=${strength}"
  rm -f "metrics/summary_seed_${SEED}_client_0.csv" \
        "metrics/round_metrics_seed_${SEED}_client_0.csv" \
        "metrics/comm_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
  set +e
  env JOB_ID="${job_id}" DATASET="${DATASET}" N_CLIENTS="${N_CLIENTS}" N_ROUNDS="${N_ROUNDS}" N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" N_CLIENT_DATA="${N_CLIENT_DATA}" PRIVATE_MODEL="${PRIVATE_MODEL}" PROXY_MODEL="${PROXY_MODEL}" \
    OPTIMIZER="${OPTIMIZER}" OPTIMIZER_TYPE="${OPTIMIZER_TYPE}" LR="${LR}" DML_WEIGHT="${DML_WEIGHT}" MAJOR_PERCENT="${MAJOR_PERCENT}" \
    MALICIOUS_CLIENTS="${mal_clients}" MALICIOUS_MODE="${mode}" MALICIOUS_STRENGTH="${strength}" LABEL_FLIP_PROB=0 \
    MALICIOUS_ROUNDS_MODE=all MALICIOUS_ROUNDS_RATIO=1.0 \
    CHAIN_USE_IPFS="${CHAIN_USE_IPFS}" ENCRYPT_PAYLOADS="${ENCRYPT_PAYLOADS}" CHAIN_REQUIRE_ZK_VERIFY="${CHAIN_REQUIRE_ZK_VERIFY}" \
    REJECT_ROUND_ON_ERROR="${REJECT_ROUND_ON_ERROR}" AGGREGATE_VERIFIED_ONLY="${AGGREGATE_VERIFIED_ONLY}" \
    CHAIN_MIN_VERIFIED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS}" DELEGATE_STRICT="${DELEGATE_STRICT}" \
    RUST_PROVE_VERIFY_EACH_ROUND="${RUST_PROVE_VERIFY_EACH_ROUND}" RUST_VERIFY_EACH_ROUND="${RUST_VERIFY_EACH_ROUND}" \
    RUST_POST_TRAIN_PROVE_VERIFY="${RUST_POST_TRAIN_PROVE_VERIFY}" \
    RUST_K="${RUST_K}" RUST_K_MAX="${RUST_K_MAX}" VERIFY_STRICT_VK_HASH="${VERIFY_STRICT_VK_HASH}" \
    ONCHAIN_WRITE_RESULT="${ONCHAIN_WRITE_RESULT}" CHAIN_NETWORK="${CHAIN_NETWORK}" MAILBOX_ADDRESS="${MAILBOX_ADDRESS}" \
    DEPLOY_MAILBOX_IF_MISSING="${DEPLOY_MAILBOX_IF_MISSING}" \
    bash run_chain_agg_verify.sh < /dev/null > "${case_dir}/run.log" 2>&1
  local rc=$?
  set -e

  cp -f metrics/summary_seed_${SEED}_client_0.csv "${case_dir}/summary_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${case_dir}/round_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${case_dir}/comm_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true

  local receipts="chain_payloads/${job_id}/verify_receipts_${job_id}.json"
  local train_stderr="results/chain_agg_verify/${job_id}/train_stderr.log"
  local summary_csv="${case_dir}/summary_seed_${SEED}_client_0.csv"
  local round_csv="${case_dir}/round_metrics_seed_${SEED}_client_0.csv"
  local comm_csv="${case_dir}/comm_metrics_seed_${SEED}_client_0.csv"
  local out_json="${case_dir}/metrics.json"
  python scripts/supplement/summarize_attack_case.py \
    --job-id "${job_id}" \
    --receipts "${receipts}" \
    --train-stderr "${train_stderr}" \
    --summary-csv "${summary_csv}" \
    --round-csv "${round_csv}" \
    --comm-csv "${comm_csv}" \
    --malicious-clients "${mal_clients}" \
    --out-json "${out_json}" > "${case_dir}/metrics_stdout.json" 2>&1 || true

  echo "${attack},${mode},${strength},${job_id},${rc},\"${mal_clients}\"" >> "${OUT_DIR}/cases.csv"
  log "done attack=${attack} rc=${rc}"
}

while IFS= read -r attack; do
  [[ -z "${attack}" ]] && continue
  case "${attack}" in
    clean)     run_one clean none 0.0 '[]' ;;
    tampered)  run_one tampered tampered_update 0.05 "${MAL_CLIENTS}" ;;
    forged)    run_one forged forged_submission 0.05 "${MAL_CLIENTS}" ;;
    stale)     run_one stale stale_update 0.0 "${MAL_CLIENTS}" ;;
    malformed) run_one malformed malformed_update 0.0 "${MAL_CLIENTS}" ;;
    poisoned)  run_one poisoned poisoned_update 1.0 "${MAL_CLIENTS}" ;;
    *)
      echo "[WARN] unknown attack=${attack}, skip"
      ;;
  esac
done < "${OUT_DIR}/attacks.txt"

python - "${OUT_DIR}" <<'PY'
import csv, json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
rows = list(csv.DictReader((out_dir / "cases.csv").open("r", encoding="utf-8")))
table = []
clean = None
for r in rows:
    atk = r["attack"]
    mpath = out_dir / atk / "metrics.json"
    m = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    row = {
        "attack": atk,
        "mode": r["mode"],
        "rc": int(r["rc"]),
        "malicious_clients": r["malicious_clients"],
        "rejected_malicious_updates": m.get("rejected_malicious_updates"),
        "total_malicious_updates": m.get("total_malicious_updates"),
        "false_accept_rate": m.get("false_accept_rate"),
        "false_reject_rate": m.get("false_reject_rate"),
        "final_test_accuracy": m.get("final_test_accuracy"),
        "convergence_round_90pct_final": m.get("convergence_round_90pct_final"),
        "avg_round_latency_s": m.get("avg_round_latency_s"),
        "avg_aggregation_latency_s": m.get("avg_aggregation_latency_s"),
    }
    if atk == "clean":
        clean = row
    table.append(row)

if clean:
    ca = clean.get("final_test_accuracy")
    cc = clean.get("convergence_round_90pct_final")
    cl = clean.get("avg_round_latency_s")
    for row in table:
        a = row.get("final_test_accuracy")
        c = row.get("convergence_round_90pct_final")
        l = row.get("avg_round_latency_s")
        row["final_acc_drop_vs_clean"] = (ca - a) if (ca is not None and a is not None) else None
        row["conv_round_delta_vs_clean"] = (c - cc) if (c is not None and cc is not None) else None
        row["round_latency_delta_s_vs_clean"] = (l - cl) if (l is not None and cl is not None) else None
else:
    for row in table:
        row["final_acc_drop_vs_clean"] = None
        row["conv_round_delta_vs_clean"] = None
        row["round_latency_delta_s_vs_clean"] = None

fields = [
    "attack","mode","rc","malicious_clients",
    "rejected_malicious_updates","total_malicious_updates",
    "false_accept_rate","false_reject_rate",
    "final_test_accuracy","final_acc_drop_vs_clean",
    "convergence_round_90pct_final","conv_round_delta_vs_clean",
    "avg_round_latency_s","round_latency_delta_s_vs_clean",
    "avg_aggregation_latency_s",
]
out_csv = out_dir / "attack_type_metrics.csv"
with out_csv.open("w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for row in table:
        w.writerow(row)

print(f"[ok] {out_csv}")
for row in table:
    print(row)
PY

log "attack type sweep completed: ${OUT_DIR}"
