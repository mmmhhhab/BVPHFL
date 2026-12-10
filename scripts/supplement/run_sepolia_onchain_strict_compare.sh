#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/sepolia_onchain_strict_compare_${TS}}"
mkdir -p "${OUT_DIR}/logs" "${OUT_DIR}/manifests" "${OUT_DIR}/summary"

SEED="${SEED:-0}"
DATASET="${DATASET:-}"
DATASET_TEMPLATE="${DATASET_TEMPLATE:-fed_maternal_health___NCLIENTS__c}"
PRIVATE_MODEL="${PRIVATE_MODEL:-HeartMLP}"
PROXY_MODEL="${PROXY_MODEL:-HeartMLP}"
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-128}"
DML_WEIGHT="${DML_WEIGHT:-0.2}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.3}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-0}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"
COUNTS="${COUNTS:-4 8 16 32 50}"
CHAIN_NETWORK="${CHAIN_NETWORK:-sepolia}"

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

preflight_sepolia() {
  log "preflight: check blockchain/.env + Sepolia RPC"
  (
    cd "${ROOT_DIR}/blockchain"
    node - <<'JS'
const fs = require('fs');
const path = require('path');
require('dotenv').config({ path: path.join(process.cwd(), '.env') });
const { ethers } = require('ethers');

(async () => {
  const rpc = process.env.RPC_URL || '';
  const pk = process.env.PRIVATE_KEY || '';
  if (!rpc) throw new Error('blockchain/.env 缺少 RPC_URL');
  if (!pk) throw new Error('blockchain/.env 缺少 PRIVATE_KEY');
  if (rpc.includes('127.0.0.1') || rpc.includes('localhost')) {
    throw new Error(`RPC_URL 仍是本地地址: ${rpc}`);
  }
  const provider = new ethers.JsonRpcProvider(rpc);
  const net = await provider.getNetwork();
  if (Number(net.chainId) !== 11155111) {
    throw new Error(`当前 chainId=${net.chainId.toString()}，不是 Sepolia(11155111)`);
  }
  const wallet = new ethers.Wallet(pk, provider);
  const bal = await provider.getBalance(wallet.address);
  if (bal <= 0n) {
    throw new Error(`账户 ${wallet.address} 余额为 0，请先充值 Sepolia ETH`);
  }
  const gasPrice = await provider.getFeeData();
  const out = {
    ok: true,
    chainId: Number(net.chainId),
    address: wallet.address,
    balanceEth: ethers.formatEther(bal),
    gasPriceWei: gasPrice.gasPrice?.toString?.() || null,
    maxFeePerGasWei: gasPrice.maxFeePerGas?.toString?.() || null,
  };
  console.log(JSON.stringify(out, null, 2));
})().catch((e) => {
  console.error(String(e && e.message || e));
  process.exit(1);
});
JS
  ) | tee "${OUT_DIR}/summary/sepolia_preflight.json"
}

run_chain_case() {
  local n_clients="$1"
  local name="chain_${n_clients}c_1r"
  local job_id="${name}_${TS}"
  local log_file="${OUT_DIR}/logs/${name}.log"
  local dataset_name="${DATASET}"
  if [[ -z "${dataset_name}" ]]; then
    dataset_name="$(python - "${DATASET_TEMPLATE}" "${n_clients}" <<'PY'
import sys
print(sys.argv[1].replace("{n_clients}", sys.argv[2]))
PY
)"
    dataset_name="${dataset_name//__NCLIENTS__/${n_clients}}"
  fi

  log "start chain case: clients=${n_clients} dataset=${dataset_name} job_id=${job_id}"
  set +e
  env JOB_ID="${job_id}" \
    DATASET="${dataset_name}" \
    N_CLIENTS="${n_clients}" \
    N_CLIENT_DATA="${N_CLIENT_DATA}" \
    N_ROUNDS=1 \
    N_EPOCHS="${N_EPOCHS}" \
    BATCH_SIZE="${BATCH_SIZE}" \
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
    CHAIN_NETWORK="${CHAIN_NETWORK}" \
    CHAIN_USE_IPFS=0 \
    ENCRYPT_PAYLOADS=0 \
    CHAIN_REQUIRE_ZK_VERIFY=1 \
    REJECT_ROUND_ON_ERROR=1 \
    AGGREGATE_VERIFIED_ONLY=1 \
    CHAIN_MIN_VERIFIED_CLIENTS=1 \
    CHAIN_REQUIRE_SIGNATURE=0 \
    DELEGATE_REQUIRE_SIGNATURE=0 \
    DELEGATE_VERIFY_PROOF=1 \
    DELEGATE_REQUIRE_GRADIENT_HASH=1 \
    DELEGATE_STRICT=1 \
    RUST_PROVE_VERIFY_EACH_ROUND=1 \
    RUST_VERIFY_EACH_ROUND=0 \
    RUST_POST_TRAIN_PROVE_VERIFY=0 \
    RUST_PROOF_TYPE=training \
    RUST_K=18 \
    RUST_K_MAX=18 \
    RUST_PROVE_PARALLELISM=1 \
    RUST_RUN_DP_TESTS=0 \
    RUST_TRAINING_USE_WITNESS=1 \
    RUST_ROUND_ROOT_ONLY_VERIFY=1 \
    RUST_ROUND_ROOT_K=18 \
    RUST_ROUND_ROOT_K_MAX=21 \
    CHAIN_VERIFY_ROOT_ONCHAIN=1 \
    CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
    ONCHAIN_VERIFY_MODE=both \
    ONCHAIN_WRITE_RESULT=0 \
    HALO2_EVM_SAFE_VERIFIER=1 \
    CHAIN_GRADIENT_TIMEOUT=3600 \
    bash run_chain_agg_verify.sh >"${log_file}" 2>&1
  local rc=$?
  set -e

  echo "${name},${job_id},${n_clients},${rc},${log_file}" >> "${OUT_DIR}/manifests/chain_cases.csv"
  log "done chain case: ${name} (rc=${rc})"
  if [[ "${rc}" -ne 0 ]]; then
    return "${rc}"
  fi

  log "export non-recursive stage proofs on ${CHAIN_NETWORK}: ${job_id}"
  python scripts/supplement/export_nonrecursive_onchain_metrics.py \
    --project-root "${ROOT_DIR}" \
    --job-id "${job_id}" \
    --network "${CHAIN_NETWORK}" \
    > "${OUT_DIR}/logs/${name}_nonrecursive_export.json" 2>&1
}

echo "name,job_id,n_clients,rc,log_file" > "${OUT_DIR}/manifests/chain_cases.csv"
preflight_sepolia

for nc in ${COUNTS}; do
  run_chain_case "${nc}"
done

python scripts/supplement/summarize_sepolia_onchain_strict_compare.py "${OUT_DIR}" \
  > "${OUT_DIR}/summary/sepolia_onchain_strict_compare.json"

log "suite completed: ${OUT_DIR}"
