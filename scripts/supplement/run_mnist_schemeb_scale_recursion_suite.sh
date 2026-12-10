#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/mnist_schemeb_scale_recursion_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests" "${OUT_DIR}/summary"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

MPI_LOCAL_ARGS=(
  --oversubscribe
  --mca pml ob1
  --mca btl self,vader
  --mca btl_vader_single_copy_mechanism none
  --mca oob_tcp_if_include lo
  --mca btl_tcp_if_include lo
)

SEED="${SEED:-0}"
DATASET="${DATASET:-mnist}"
PRIVATE_MODEL="${PRIVATE_MODEL:-EnhancedZKFriendlyCNN}"
PROXY_MODEL="${PROXY_MODEL:-cnn1}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-0}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"

ATTACK_ROUNDS="${ATTACK_ROUNDS:-30}"
SCALING_ROUNDS="${SCALING_ROUNDS:-30}"
ATTACK_STRENGTH="${ATTACK_STRENGTH:-5.0}"

copy_metrics() {
  local dst="$1"
  mkdir -p "${dst}"
  cp -f metrics/summary_seed_${SEED}_client_0.csv "${dst}/summary_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${dst}/round_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${dst}/comm_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
}

run_file_case() {
  local name="$1"; shift
  local n_clients="$1"; shift
  local n_rounds="$1"; shift
  local malicious_clients="$1"; shift
  local malicious_mode="$1"; shift
  local malicious_strength="$1"; shift

  local case_dir="${OUT_DIR}/${name}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  mkdir -p "${case_dir}"

  rm -f metrics/summary_seed_${SEED}_client_0.csv \
        metrics/round_metrics_seed_${SEED}_client_0.csv \
        metrics/comm_metrics_seed_${SEED}_client_0.csv 2>/dev/null || true

  log "start file case: ${name}"
  set +e
  mpiexec "${MPI_LOCAL_ARGS[@]}" -n "${n_clients}" \
    python run_exp.py \
      --comm_backend file \
      --file_gradient_aggregation 1 \
      --dataset "${DATASET}" \
      --algorithm ProxyFL \
      --partition_type class \
      --n_clients "${n_clients}" \
      --n_client_data "${N_CLIENT_DATA}" \
      --private_model_type "${PRIVATE_MODEL}" \
      --proxy_model_type "${PROXY_MODEL}" \
      --optimizer "${OPTIMIZER}" \
      --optimizer_type "${OPTIMIZER_TYPE}" \
      --lr "${LR}" \
      --n_epochs "${N_EPOCHS}" \
      --n_rounds "${n_rounds}" \
      --batch_size "${BATCH_SIZE}" \
      --dml_weight "${DML_WEIGHT}" \
      --major_percent "${MAJOR_PERCENT}" \
      --use_private_SGD "${USE_PRIVATE_SGD}" \
      --seed "${SEED}" \
      --verbose 1 \
      --malicious_clients "${malicious_clients}" \
      --malicious_mode "${malicious_mode}" \
      --malicious_strength "${malicious_strength}" \
      --result_path "${case_dir}" >"${log_file}" 2>&1
  local rc=$?
  set -e

  copy_metrics "${case_dir}/metrics"
  echo "${name},${n_clients},${n_rounds},${malicious_clients},${malicious_mode},${malicious_strength},${rc},${case_dir},${log_file}" >> "${OUT_DIR}/manifests/file_cases.csv"
  log "done file case: ${name} (rc=${rc})"
  return "${rc}"
}

run_chain_case() {
  local name="$1"; shift
  local n_clients="$1"; shift
  local rust_k="$1"; shift
  local root_k="$1"; shift

  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"

  log "start chain case: ${name}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${DATASET}" \
    N_CLIENTS="${n_clients}" \
    N_ROUNDS=1 \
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
    MAJOR_PERCENT="${MAJOR_PERCENT}" \
    DML_WEIGHT="${DML_WEIGHT}" \
    SEED="${SEED}" \
    VERBOSE=1 \
    MALICIOUS_CLIENTS="[]" \
    MALICIOUS_MODE=none \
    MALICIOUS_STRENGTH=0.0 \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_REQUIRE_SIGNATURE=1 \
    DELEGATE_REQUIRE_SIGNATURE=1 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_PROOF_TYPE=training \
    RUST_K="${rust_k}" \
    RUST_K_MAX="${rust_k}" \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_K="${root_k}" \
    RUST_ROUND_ROOT_K_MAX=22 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e

  echo "${name},${job_id},${n_clients},${rust_k},${root_k},${rc},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc}, job_id=${job_id})"
  printf '%s' "${job_id}" > "${OUT_DIR}/summary/${name}_job_id.txt"
  return "${rc}"
}

echo "name,n_clients,n_rounds,malicious_clients,malicious_mode,malicious_strength,rc,case_dir,log_file" > "${OUT_DIR}/manifests/file_cases.csv"
echo "name,job_id,n_clients,rust_k,root_k,rc,log_file" > "${OUT_DIR}/manifests/chain_cases.csv"

run_file_case attack_clean_4c30r 4 "${ATTACK_ROUNDS}" "[]" none 0.0
run_file_case attack_forged_r25_4c30r 4 "${ATTACK_ROUNDS}" "[0]" forged_submission "${ATTACK_STRENGTH}"
run_file_case attack_forged_r50_4c30r 4 "${ATTACK_ROUNDS}" "[0,1]" forged_submission "${ATTACK_STRENGTH}"
run_file_case attack_forged_r75_4c30r 4 "${ATTACK_ROUNDS}" "[0,1,2]" forged_submission "${ATTACK_STRENGTH}"

run_file_case scale_4c_30r 4 "${SCALING_ROUNDS}" "[]" none 0.0
run_file_case scale_16c_30r 16 "${SCALING_ROUNDS}" "[]" none 0.0
run_file_case scale_50c_30r 50 "${SCALING_ROUNDS}" "[]" none 0.0

run_chain_case rec_nonrec_mnist_4c1r 4 18 17
CHAIN_JOB_ID="$(cat "${OUT_DIR}/summary/rec_nonrec_mnist_4c1r_job_id.txt")"
python scripts/supplement/export_nonrecursive_onchain_metrics.py --project-root "${ROOT_DIR}" --job-id "${CHAIN_JOB_ID}" \
  > "${OUT_DIR}/summary/nonrecursive_export_stdout.json"

python - <<'PY' "${OUT_DIR}" "${ROOT_DIR}" "${CHAIN_JOB_ID}" "${ATTACK_STRENGTH}"
import csv, json, re, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
root = Path(sys.argv[2])
chain_job_id = sys.argv[3]
attack_strength = sys.argv[4]

def final_all_metrics(case_dir: Path):
    with (case_dir / "metrics" / "summary_seed_0_client_0.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    row = next(r for r in rows if r["client"] == "ALL")
    return {
        "final_private_acc_pct": float(row["final_private_acc"]) * 100.0,
        "final_proxy_acc_pct": float(row["final_proxy_acc"]) * 100.0,
        "best_private_acc_pct": float(row["best_private_acc"]) * 100.0,
        "best_proxy_acc_pct": float(row["best_proxy_acc"]) * 100.0,
    }

def avg_round_latency(log_path: Path):
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    vals = [float(x) for x in re.findall(r"\[Round \d+\] 完成，耗时: ([0-9.]+)s", txt)]
    return (sum(vals) / len(vals)) if vals else None

attack_rows = []
clean_acc = None
for name, mal_clients, mal_mode, mal_strength in [
    ("attack_clean_4c30r", "[]", "none", "0.0"),
    ("attack_forged_r25_4c30r", "[0]", "forged_submission", attack_strength),
    ("attack_forged_r50_4c30r", "[0,1]", "forged_submission", attack_strength),
    ("attack_forged_r75_4c30r", "[0,1,2]", "forged_submission", attack_strength),
]:
    case_dir = out_dir / name
    log_path = out_dir / "logs" / f"{name}.log"
    metrics = final_all_metrics(case_dir)
    avg_round = avg_round_latency(log_path)
    out = {
        "case": name,
        "malicious_clients": mal_clients,
        "malicious_mode": mal_mode,
        "malicious_strength": mal_strength,
        "final_proxy_acc_pct": round(metrics["final_proxy_acc_pct"], 2),
        "best_proxy_acc_pct": round(metrics["best_proxy_acc_pct"], 2),
        "avg_round_latency_s": round(avg_round, 2) if avg_round is not None else "",
    }
    if "clean" in name:
        clean_acc = metrics["final_proxy_acc_pct"]
        out["acc_drop_vs_clean_pp"] = 0.0
    else:
        out["acc_drop_vs_clean_pp"] = round(clean_acc - metrics["final_proxy_acc_pct"], 2) if clean_acc is not None else ""
    attack_rows.append(out)

scale_rows = []
for name in ["scale_4c_30r", "scale_16c_30r", "scale_50c_30r"]:
    case_dir = out_dir / name
    log_path = out_dir / "logs" / f"{name}.log"
    metrics = final_all_metrics(case_dir)
    avg_round = avg_round_latency(log_path)
    scale_rows.append({
        "case": name,
        "clients": int(name.split("_")[1][:-1]),
        "final_proxy_acc_pct": round(metrics["final_proxy_acc_pct"], 2),
        "best_proxy_acc_pct": round(metrics["best_proxy_acc_pct"], 2),
        "avg_round_latency_s": round(avg_round, 2) if avg_round is not None else "",
    })

chain_root = root / "results" / "chain_agg_verify" / chain_job_id
rec_verify = json.loads((chain_root / "onchain_verify" / "round_0000" / "verify_result.json").read_text(encoding="utf-8"))
nonrec_summary = json.loads((chain_root / "onchain_verify_nonrec" / "nonrecursive_summary.json").read_text(encoding="utf-8"))
root_proof = json.loads((chain_root / "rust_proofs" / "round_0000_recursive_root.aggregate.json.root.proof.json").read_text(encoding="utf-8"))

manifests = sorted((chain_root / "rust_proofs" / "stage_hash_records").glob("training_client*_round0/manifest.json"))
nonrec_count = 0
nonrec_raw_bytes = 0
for mf in manifests:
    obj = json.loads(mf.read_text(encoding="utf-8"))
    for st in obj.get("stages", []):
        nonrec_count += 1
        nonrec_raw_bytes += int(st.get("proof_size_bytes", 0) or 0)

rec_row = {
    "mode": "recursive_root",
    "verify_count_round": 1,
    "proof_bytes_round": len(root_proof.get("proof_hex", "")) // 2,
    "calldata_bytes_round": int(rec_verify.get("calldata_bytes") or 0),
    "gas_round": int(rec_verify.get("gas_used") or 0),
    "verify_tx_ms_round": int(rec_verify.get("verify_tx_ms") or 0),
}
nonrec_row = {
    "mode": "nonrecursive_stage_sum",
    "verify_count_round": nonrec_count,
    "proof_bytes_round": nonrec_raw_bytes,
    "calldata_bytes_round": int(nonrec_summary.get("calldata_bytes_sum") or 0),
    "gas_round": int(nonrec_summary.get("gas_used_sum") or 0),
    "verify_tx_ms_round": int(nonrec_summary.get("verify_tx_ms_sum") or 0),
}

summary = {
    "attack_schemeb": attack_rows,
    "scalability": scale_rows,
    "recursive_vs_nonrecursive": [rec_row, nonrec_row],
}
(out_dir / "summary" / "suite_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

write_csv(out_dir / "summary" / "table_attack_schemeb.csv", attack_rows)
write_csv(out_dir / "summary" / "table_scalability.csv", scale_rows)
write_csv(out_dir / "summary" / "table_recursive_vs_nonrecursive.csv", [rec_row, nonrec_row])

with (out_dir / "summary" / "tables.md").open("w", encoding="utf-8") as f:
    def md(title, rows):
        if not rows:
            return
        cols = list(rows[0].keys())
        f.write(f"## {title}\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for row in rows:
            f.write("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |\n")
        f.write("\n")
    md("Scheme B forged-gradient attack (file/MPI submitted-gradient aggregation)", attack_rows)
    md("Scalability (file/MPI submitted-gradient aggregation)", scale_rows)
    md("Recursive vs non-recursive on-chain verification", [rec_row, nonrec_row])

print(json.dumps(summary, ensure_ascii=False, indent=2))
PY

log "suite completed: ${OUT_DIR}"
