#!/usr/bin/env bash
set -euo pipefail

# =========================================================
# Chain 聚合 + 验真 + Rust prove/verify + 上链写入
# =========================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_ROOT}"

# -------------------------
# 基本实验参数（可改）
# -------------------------
N_CLIENTS="${N_CLIENTS:-4}"
N_ROUNDS="${N_ROUNDS:-1}"
N_EPOCHS="${N_EPOCHS:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
N_CLIENT_DATA="${N_CLIENT_DATA:-1000}"

DATASET="${DATASET:-mnist}"
PARTITION_TYPE="${PARTITION_TYPE:-class}"
ALGORITHM="${ALGORITHM:-ProxyFL}"
PRIVATE_MODEL="${PRIVATE_MODEL:-EnhancedZKFriendlyCNN}"
PROXY_MODEL="${PROXY_MODEL:-ZKFriendlyCNN}"
PRIVATE_MODEL_MAP="${PRIVATE_MODEL_MAP:-}"

# ⚠️ chain 梯度聚合路径当前只支持 SGD
OPTIMIZER="${OPTIMIZER:-sgd}"
OPTIMIZER_TYPE="${OPTIMIZER_TYPE:-sgd}"
LR="${LR:-0.01}"
USE_PRIVATE_SGD="${USE_PRIVATE_SGD:-0}"
NOISE_MULTIPLIER="${NOISE_MULTIPLIER:-1.0}"
L2_NORM_CLIP="${L2_NORM_CLIP:-1.0}"
MAJOR_PERCENT="${MAJOR_PERCENT:-0.8}"
DML_WEIGHT="${DML_WEIGHT:-0.5}"
CE_WEIGHT_PRIV="${CE_WEIGHT_PRIV:-0.4}"
KL_WEIGHT_PRIV="${KL_WEIGHT_PRIV:-0.2}"
MSE_WEIGHT_PRIV="${MSE_WEIGHT_PRIV:-0.4}"
CE_WEIGHT_PROXY="${CE_WEIGHT_PROXY:-0.0}"
KL_WEIGHT_PROXY="${KL_WEIGHT_PROXY:-1.0}"
MSE_WEIGHT_PROXY="${MSE_WEIGHT_PROXY:-0.0}"
TEMPERATURE="${TEMPERATURE:-2.0}"

SEED="${SEED:-0}"
VERBOSE="${VERBOSE:-1}"

# -------------------------
# 恶意客户端实验参数（可选）
# -------------------------
MALICIOUS_CLIENTS="${MALICIOUS_CLIENTS:-[]}"
MALICIOUS_MODE="${MALICIOUS_MODE:-none}"
MALICIOUS_STRENGTH="${MALICIOUS_STRENGTH:-0.0}"
LABEL_FLIP_PROB="${LABEL_FLIP_PROB:-0.0}"
MALICIOUS_ROUNDS_MODE="${MALICIOUS_ROUNDS_MODE:-all}"
MALICIOUS_ROUNDS_RATIO="${MALICIOUS_ROUNDS_RATIO:-0.0}"
BACKDOOR_TARGET="${BACKDOOR_TARGET:-0}"
BACKDOOR_TRIGGER_SIZE="${BACKDOOR_TRIGGER_SIZE:-3}"
BACKDOOR_TRIGGER_VALUE="${BACKDOOR_TRIGGER_VALUE:-1.0}"
TRACK_BACKDOOR_ASR="${TRACK_BACKDOOR_ASR:-0}"
NUM_CLASSES="${NUM_CLASSES:-10}"

# -------------------------
# chain / 验真参数（可改）
# -------------------------
CHAIN_USE_IPFS="${CHAIN_USE_IPFS:-0}"
ENCRYPT_PAYLOADS="${ENCRYPT_PAYLOADS:-0}"
CHAIN_REQUIRE_ZK_VERIFY="${CHAIN_REQUIRE_ZK_VERIFY:-1}"
CHAIN_TIMEOUT="${CHAIN_TIMEOUT:-1800}"
CHAIN_POLL_INTERVAL="${CHAIN_POLL_INTERVAL:-0.5}"
# 1=严格模式：任一客户端/证明/验证失败都拒绝该轮聚合（默认开启）
# 0=宽松模式：允许少量客户端失败（由 CHAIN_MIN_VERIFIED_CLIENTS/ROUND_REQUIRED_CLIENTS 控制）
REJECT_ROUND_ON_ERROR="${REJECT_ROUND_ON_ERROR:-1}"
# 1=该轮仅聚合“验证通过”的客户端；默认开启
AGGREGATE_VERIFIED_ONLY="${AGGREGATE_VERIFIED_ONLY:-1}"
CHAIN_MIN_VERIFIED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS:-}"
ROUND_REQUIRED_CLIENTS="${ROUND_REQUIRED_CLIENTS:-}"
CHAIN_SIGNING_KEY="${CHAIN_SIGNING_KEY:-${PROJECT_ROOT}/keys/client___RANK__.key}"
CHAIN_SIGNING_KEY="${CHAIN_SIGNING_KEY//__RANK__/\{rank\}}"
CHAIN_REQUIRE_SIGNATURE="${CHAIN_REQUIRE_SIGNATURE:-1}"

# -------------------------
# Rust prove / verify（可改）
# -------------------------
# 1) 每轮在 delegate worker 前，自动跑 prove/verify（确保 --verify-proof 可通过）
RUST_PROVE_VERIFY_EACH_ROUND="${RUST_PROVE_VERIFY_EACH_ROUND:-1}"
# 2) 训练结束后，再做一次全量 prove/verify
RUST_POST_TRAIN_PROVE_VERIFY="${RUST_POST_TRAIN_PROVE_VERIFY:-0}"
# 证明类型：delegate worker 当前按 training proof 检查
RUST_PROOF_TYPE="${RUST_PROOF_TYPE:-training}"
RUST_K="${RUST_K:-18}"
RUST_K_MAX="${RUST_K_MAX:-22}"
RUST_PROVE_PARALLELISM="${RUST_PROVE_PARALLELISM:-1}" # >1 时按客户端并行 prove
RUST_FEATURES="${RUST_FEATURES:-}"                 # 例如 "gpu_icicle_fft"
RUST_FORCE_RECOMPILE="${RUST_FORCE_RECOMPILE:-0}"
RUST_VERIFY_EACH_ROUND="${RUST_VERIFY_EACH_ROUND:-1}"
RUST_RUN_DP_TESTS="${RUST_RUN_DP_TESTS:-0}"        # 1=每次 prove 前跑 dp fixture 测试（较慢）
RUST_TRAINING_USE_WITNESS="${RUST_TRAINING_USE_WITNESS:-1}"
# 递归优化链路：每轮先批量生成客户端证明，再聚合为“轮次根证明”，delegate 仅验证该根证明
# 取值: 0|1|auto（auto=当 PROOF_SYSTEM 含 recursive 时自动开启）
RUST_ROUND_ROOT_ONLY_VERIFY="${RUST_ROUND_ROOT_ONLY_VERIFY:-auto}"
RUST_ROUND_ROOT_K="${RUST_ROUND_ROOT_K:-17}"
RUST_ROUND_ROOT_K_MAX="${RUST_ROUND_ROOT_K_MAX:-22}"
RUST_ROUND_ROOT_VERIFY_LOCAL="${RUST_ROUND_ROOT_VERIFY_LOCAL:-0}" # 1=生成后先本地 verify-aggregation-root 一次
# 是否在 verify-proof 时强制 VK hash 严格一致（cnn1 staged proof 在部分版本会误报不一致）
# 默认关闭以保证主流程稳定；如需强校验可设为 1。
VERIFY_STRICT_VK_HASH="${VERIFY_STRICT_VK_HASH:-0}"

# -------------------------
# delegate worker（强制 verify-proof）
# -------------------------
DELEGATE_STRICT="${DELEGATE_STRICT:-1}"
DELEGATE_REQUIRE_SIGNATURE="${DELEGATE_REQUIRE_SIGNATURE:-${CHAIN_REQUIRE_SIGNATURE}}"
DELEGATE_VERIFY_PROOF="${DELEGATE_VERIFY_PROOF:-1}"
DELEGATE_REQUIRE_GRADIENT_HASH="${DELEGATE_REQUIRE_GRADIENT_HASH:-1}"

# -------------------------
# 合约写入参数（FLMailbox）
# -------------------------
ONCHAIN_WRITE_RESULT="${ONCHAIN_WRITE_RESULT:-0}"
CHAIN_NETWORK="${CHAIN_NETWORK:-localhost}"         # hardhat network 名称
MAILBOX_ADDRESS="${MAILBOX_ADDRESS:-}"              # 留空则自动读 deployments/<network>.json
DEPLOY_MAILBOX_IF_MISSING="${DEPLOY_MAILBOX_IF_MISSING:-1}"       # 留空地址且部署记录不存在时自动部署
ONCHAIN_ROUND_ID="${ONCHAIN_ROUND_ID:-}"            # 留空默认最后一轮 (N_ROUNDS-1)
ONCHAIN_FROM_ID="${ONCHAIN_FROM_ID:-0}"
ONCHAIN_TO_ID="${ONCHAIN_TO_ID:-0}"
ONCHAIN_URI_PREFIX="${ONCHAIN_URI_PREFIX:-file://}"
# 真正链上验证（recursive root -> EVM verifier -> 合约调用）
CHAIN_VERIFY_ROOT_ONCHAIN="${CHAIN_VERIFY_ROOT_ONCHAIN:-0}"
CHAIN_REQUIRE_ROOT_ONCHAIN="${CHAIN_REQUIRE_ROOT_ONCHAIN:-${CHAIN_VERIFY_ROOT_ONCHAIN}}"
ONCHAIN_VERIFY_MODE="${ONCHAIN_VERIFY_MODE:-both}"  # call|both
ONCHAIN_VERIFY_GAS_LIMIT="${ONCHAIN_VERIFY_GAS_LIMIT:-12000000}"
PROXYZK_ONCHAIN_BIN="${PROXYZK_ONCHAIN_BIN:-${PROJECT_ROOT}/model/target/release-no-lto/proxyzk}"
HALO2_EVM_SAFE_VERIFIER="${HALO2_EVM_SAFE_VERIFIER:-1}"

# -------------------------
# 运行路径（通常不用改）
# -------------------------
PYTHON_BIN="${PYTHON_BIN:-python3}"
MPI_LAUNCHER="${MPI_LAUNCHER:-mpiexec}"
NPM_BIN="${NPM_BIN:-npx}"
# MPI 启动稳定性配置（默认仅走本机回环接口，避免多网卡/容器环境抖动）
MPI_USE_LOCALHOST_ONLY="${MPI_USE_LOCALHOST_ONLY:-1}"
# 本机单机大客户端数实验时，默认允许 oversubscribe，避免 16/32 client 被 slot 数拦截
MPI_ALLOW_OVERSUBSCRIBE="${MPI_ALLOW_OVERSUBSCRIBE:-1}"
# 额外 MPI 参数（可通过环境变量追加，例如: MPI_EXTRA_ARGS="--bind-to none"）
MPI_EXTRA_ARGS="${MPI_EXTRA_ARGS:-}"

JOB_ID="${JOB_ID:-chain_agg_$(date +%Y%m%d_%H%M%S)}"
PAYLOAD_DIR="${PAYLOAD_DIR:-${PROJECT_ROOT}/chain_payloads/${JOB_ID}}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/results/chain_agg_verify}"
RESULT_DIR="${RESULT_ROOT}/${JOB_ID}"
PROOF_DIR="${RESULT_DIR}/proof"
PROXYZK_EXPORT_DIR="${RESULT_DIR}/proof_proxyzk"
RECEIPTS_PATH="${PAYLOAD_DIR}/verify_receipts_${JOB_ID}.json"
TRAIN_STDOUT="${RESULT_DIR}/train_stdout.log"
TRAIN_STDERR="${RESULT_DIR}/train_stderr.log"

RUST_OUTPUT_DIR="${RESULT_DIR}/rust_proofs"
RUST_POST_OUTPUT_DIR="${RESULT_DIR}/rust_proofs_post_train"
FINAL_SUMMARY_JSON="${RESULT_DIR}/chain_agg_verify_summary.json"
ONCHAIN_POST_RESULT_JSON="${RESULT_DIR}/onchain_post_result.json"

PROXYZK_BIN="${PROJECT_ROOT}/model/target/release/proxyzk"
BLOCKCHAIN_DIR="${PROJECT_ROOT}/blockchain"
DEPLOYMENT_JSON="${BLOCKCHAIN_DIR}/deployments/${CHAIN_NETWORK}.json"

mkdir -p "${PAYLOAD_DIR}" "${RESULT_DIR}" "${PROOF_DIR}" "${PROXYZK_EXPORT_DIR}" "${RUST_OUTPUT_DIR}" "${RUST_POST_OUTPUT_DIR}"

echo "===================================================="
echo "[chain-agg] JOB_ID=${JOB_ID}"
echo "[chain-agg] PAYLOAD_DIR=${PAYLOAD_DIR}"
echo "[chain-agg] RECEIPTS=${RECEIPTS_PATH}"
echo "[chain-agg] RESULT_DIR=${RESULT_DIR}"
echo "[chain-agg] PROOF_DIR=${PROOF_DIR}"
echo "[chain-agg] PROXYZK_EXPORT_DIR=${PROXYZK_EXPORT_DIR}"
echo "[chain-agg] RUST_OUTPUT_DIR=${RUST_OUTPUT_DIR}"
echo "===================================================="

require_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "[ERROR] 找不到命令: ${cmd}" >&2
    exit 1
  fi
}

require_cmd "${PYTHON_BIN}"
require_cmd "${MPI_LAUNCHER}"
require_cmd "${NPM_BIN}"

to_lower() {
  echo "$1" | tr '[:upper:]' '[:lower:]'
}

is_truthy() {
  local v
  v="$(to_lower "${1:-}")"
  [[ "${v}" == "1" || "${v}" == "true" || "${v}" == "yes" || "${v}" == "on" ]]
}

ROUND_ROOT_ONLY_ENABLED=0
case "$(to_lower "${RUST_ROUND_ROOT_ONLY_VERIFY}")" in
  1|true|yes|on)
    ROUND_ROOT_ONLY_ENABLED=1
    ;;
  0|false|no|off)
    ROUND_ROOT_ONLY_ENABLED=0
    ;;
  auto|"")
    if [[ "$(to_lower "${PROOF_SYSTEM:-}")" == *recursive* ]]; then
      ROUND_ROOT_ONLY_ENABLED=1
    fi
    ;;
  *)
    echo "[chain-agg] ⚠️ 无法识别 RUST_ROUND_ROOT_ONLY_VERIFY=${RUST_ROUND_ROOT_ONLY_VERIFY}，按关闭处理"
    ROUND_ROOT_ONLY_ENABLED=0
    ;;
esac

if [[ "${ROUND_ROOT_ONLY_ENABLED}" == "1" && "${RUST_PROVE_VERIFY_EACH_ROUND}" != "1" ]]; then
  echo "[ERROR] RUST_ROUND_ROOT_ONLY_VERIFY 启用时，必须设置 RUST_PROVE_VERIFY_EACH_ROUND=1" >&2
  exit 1
fi

if [[ ! "${RUST_PROVE_PARALLELISM}" =~ ^[0-9]+$ || "${RUST_PROVE_PARALLELISM}" -lt 1 ]]; then
  echo "[chain-agg] ⚠️ 非法 RUST_PROVE_PARALLELISM=${RUST_PROVE_PARALLELISM}，回退为 1"
  RUST_PROVE_PARALLELISM=1
fi

MPI_ARGS=()
if [[ "${MPI_USE_LOCALHOST_ONLY}" == "1" ]]; then
  MPI_ARGS+=(
    --mca pml ob1
    --mca btl self,vader
    --mca btl_vader_single_copy_mechanism none
    --mca oob_tcp_if_include lo
    --mca btl_tcp_if_include lo
  )
fi
if [[ "${MPI_ALLOW_OVERSUBSCRIBE}" == "1" ]]; then
  MPI_ARGS+=(
    --oversubscribe
    --bind-to none
    --map-by slot
  )
fi
if [[ -n "${MPI_EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  _extra_args=( ${MPI_EXTRA_ARGS} )
  MPI_ARGS+=("${_extra_args[@]}")
fi

if [[ -z "${CHAIN_MIN_VERIFIED_CLIENTS}" ]]; then
  if [[ "${REJECT_ROUND_ON_ERROR}" == "1" ]]; then
    CHAIN_MIN_VERIFIED_CLIENTS="${N_CLIENTS}"
  elif [[ "${AGGREGATE_VERIFIED_ONLY}" == "1" ]]; then
    CHAIN_MIN_VERIFIED_CLIENTS=1
  elif [[ "${N_CLIENTS}" -gt 1 ]]; then
    CHAIN_MIN_VERIFIED_CLIENTS=$((N_CLIENTS - 1))
  else
    CHAIN_MIN_VERIFIED_CLIENTS=1
  fi
fi
if [[ -z "${ROUND_REQUIRED_CLIENTS}" ]]; then
  ROUND_REQUIRED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS}"
fi
if [[ "${CHAIN_MIN_VERIFIED_CLIENTS}" -gt "${N_CLIENTS}" ]]; then
  CHAIN_MIN_VERIFIED_CLIENTS="${N_CLIENTS}"
fi
if [[ "${CHAIN_MIN_VERIFIED_CLIENTS}" -lt 1 ]]; then
  CHAIN_MIN_VERIFIED_CLIENTS=1
fi
if [[ "${ROUND_REQUIRED_CLIENTS}" -gt "${N_CLIENTS}" ]]; then
  ROUND_REQUIRED_CLIENTS="${N_CLIENTS}"
fi
if [[ "${ROUND_REQUIRED_CLIENTS}" -lt 1 ]]; then
  ROUND_REQUIRED_CLIENTS=1
fi
if [[ "${ROUND_REQUIRED_CLIENTS}" -lt "${CHAIN_MIN_VERIFIED_CLIENTS}" ]]; then
  ROUND_REQUIRED_CLIENTS="${CHAIN_MIN_VERIFIED_CLIENTS}"
fi

echo "[chain-agg] ROUND_REQUIRED_CLIENTS=${ROUND_REQUIRED_CLIENTS}, CHAIN_MIN_VERIFIED_CLIENTS=${CHAIN_MIN_VERIFIED_CLIENTS}"
echo "[chain-agg] REJECT_ROUND_ON_ERROR=${REJECT_ROUND_ON_ERROR}"
echo "[chain-agg] AGGREGATE_VERIFIED_ONLY=${AGGREGATE_VERIFIED_ONLY}, DELEGATE_STRICT=${DELEGATE_STRICT}"
echo "[chain-agg] DELEGATE_VERIFY_PROOF=${DELEGATE_VERIFY_PROOF}"
echo "[chain-agg] CHAIN_REQUIRE_SIGNATURE=${CHAIN_REQUIRE_SIGNATURE}, DELEGATE_REQUIRE_SIGNATURE=${DELEGATE_REQUIRE_SIGNATURE}, DELEGATE_REQUIRE_GRADIENT_HASH=${DELEGATE_REQUIRE_GRADIENT_HASH}"
echo "[chain-agg] CHAIN_USE_IPFS=${CHAIN_USE_IPFS}, CHAIN_REQUIRE_ZK_VERIFY=${CHAIN_REQUIRE_ZK_VERIFY}, ENCRYPT_PAYLOADS=${ENCRYPT_PAYLOADS}"
echo "[chain-agg] RUST_PROVE_VERIFY_EACH_ROUND=${RUST_PROVE_VERIFY_EACH_ROUND}, RUST_VERIFY_EACH_ROUND=${RUST_VERIFY_EACH_ROUND}"
echo "[chain-agg] RUST_PROVE_PARALLELISM=${RUST_PROVE_PARALLELISM}, ROUND_ROOT_ONLY_ENABLED=${ROUND_ROOT_ONLY_ENABLED} (raw=${RUST_ROUND_ROOT_ONLY_VERIFY})"
echo "[chain-agg] ROUND_ROOT_K=${RUST_ROUND_ROOT_K}..${RUST_ROUND_ROOT_K_MAX}, ROUND_ROOT_VERIFY_LOCAL=${RUST_ROUND_ROOT_VERIFY_LOCAL}"
echo "[chain-agg] VERIFY_STRICT_VK_HASH=${VERIFY_STRICT_VK_HASH}"
echo "[chain-agg] ONCHAIN_WRITE_RESULT=${ONCHAIN_WRITE_RESULT}, RUST_POST_TRAIN_PROVE_VERIFY=${RUST_POST_TRAIN_PROVE_VERIFY}"
echo "[chain-agg] CHAIN_VERIFY_ROOT_ONCHAIN=${CHAIN_VERIFY_ROOT_ONCHAIN}, CHAIN_REQUIRE_ROOT_ONCHAIN=${CHAIN_REQUIRE_ROOT_ONCHAIN}, ONCHAIN_VERIFY_MODE=${ONCHAIN_VERIFY_MODE}"
echo "[chain-agg] HALO2_EVM_SAFE_VERIFIER=${HALO2_EVM_SAFE_VERIFIER}"
echo "[chain-agg] OPTIMIZER=${OPTIMIZER}, OPTIMIZER_TYPE=${OPTIMIZER_TYPE}, LR=${LR}"
echo "[chain-agg] DP: USE_PRIVATE_SGD=${USE_PRIVATE_SGD}, NOISE_MULTIPLIER=${NOISE_MULTIPLIER}, L2_NORM_CLIP=${L2_NORM_CLIP}"
echo "[chain-agg] DML_WEIGHT=${DML_WEIGHT}, MAJOR_PERCENT=${MAJOR_PERCENT}"
echo "[chain-agg] PRIVATE_MODEL=${PRIVATE_MODEL}, PROXY_MODEL=${PROXY_MODEL}, PRIVATE_MODEL_MAP=${PRIVATE_MODEL_MAP:-<empty>}"
echo "[chain-agg] MALICIOUS: clients=${MALICIOUS_CLIENTS}, mode=${MALICIOUS_MODE}, strength=${MALICIOUS_STRENGTH}, label_flip_prob=${LABEL_FLIP_PROB}, rounds_mode=${MALICIOUS_ROUNDS_MODE}, rounds_ratio=${MALICIOUS_ROUNDS_RATIO}"
echo "[chain-agg] MPI: launcher=${MPI_LAUNCHER}, args=${MPI_ARGS[*]:-<none>}"

check_mpi_runtime() {
  local ntest=2
  if [[ "${N_CLIENTS}" -lt 2 ]]; then
    ntest=1
  fi
  if ! "${MPI_LAUNCHER}" "${MPI_ARGS[@]}" -n "${ntest}" /bin/true >/dev/null 2>&1; then
    echo "[ERROR] MPI 预检查失败：无法启动 ${ntest} 个 MPI 进程。" >&2
    echo "[ERROR] 可尝试: MPI_USE_LOCALHOST_ONLY=1 或设置 MPI_EXTRA_ARGS（例如 --bind-to none）。" >&2
    return 1
  fi
  return 0
}

zk_run() {
  # 统一入口，避免每次写长命令
  local run_dp_tests="false"
  if [[ "${RUST_RUN_DP_TESTS}" == "1" ]]; then
    run_dp_tests="true"
  fi
  local training_use_witness="true"
  if [[ "${RUST_TRAINING_USE_WITNESS}" == "0" ]]; then
    training_use_witness="false"
  fi
  # 关键：禁用 zk_run.sh 的 training 自动发现模式，严格按 CLIENT_START/ROUND_START/N_ROUNDS 范围执行，
  # 否则会把历史轮次重复证明，导致“第 r 轮 prove 重新跑 0..r-1 轮”。
  env RUN_DP_TESTS="${run_dp_tests}" TRAINING_USE_WITNESS="${training_use_witness}" AUTO_DETECT_TRAINING_INPUTS=false \
    bash "${PROJECT_ROOT}/model/zk_run.sh" "$@"
}

proof_glob_for_round() {
  local round_idx="$1"
  case "${RUST_PROOF_TYPE}" in
    training) echo "training_client*_round${round_idx}.proof" ;;
    inference) echo "inference_client*_round${round_idx}.proof" ;;
    dp) echo "dp_client*_round${round_idx}.proof" ;;
    mutual) echo "mutual_client*_round${round_idx}.proof" ;;
    *) echo "*client*_round${round_idx}.proof" ;;
  esac
}

proof_glob_all_rounds() {
  case "${RUST_PROOF_TYPE}" in
    training) echo "training_client*_round*.proof" ;;
    inference) echo "inference_client*_round*.proof" ;;
    dp) echo "dp_client*_round*.proof" ;;
    mutual) echo "mutual_client*_round*.proof" ;;
    *) echo "*client*_round*.proof" ;;
  esac
}

ensure_proxyzk_binary() {
  if [[ "${RUST_FORCE_RECOMPILE}" == "1" || ! -x "${PROXYZK_BIN}" ]]; then
    echo "[chain-agg] 编译 proxyzk（二进制缺失或强制重编译）..."
    if [[ -n "${RUST_FEATURES}" ]]; then
      zk_run ACTION=compile FEATURES="${RUST_FEATURES}"
    else
      zk_run ACTION=compile
    fi
  else
    echo "[chain-agg] 复用现有 proxyzk: ${PROXYZK_BIN}"
  fi
  if [[ ! -x "${PROXYZK_BIN}" ]]; then
    echo "[ERROR] proxyzk 编译后仍不存在: ${PROXYZK_BIN}" >&2
    exit 1
  fi
}

generate_signing_key_file() {
  local key_path="$1"
  "${PYTHON_BIN}" - "${key_path}" <<'PY'
import base64
import sys
from pathlib import Path

from ecdsa import SECP256k1, SigningKey

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
sk = SigningKey.generate(curve=SECP256k1)
out.write_text(base64.urlsafe_b64encode(sk.to_string()).decode("ascii"), encoding="utf-8")
PY
}

ensure_signing_keys() {
  if [[ "${CHAIN_REQUIRE_SIGNATURE}" != "1" && "${DELEGATE_REQUIRE_SIGNATURE}" != "1" ]]; then
    return 0
  fi

  local generated=0
  local key_path
  if [[ "${CHAIN_SIGNING_KEY}" == *"{rank}"* ]]; then
    local cid
    for ((cid=0; cid<N_CLIENTS; cid++)); do
      key_path="${CHAIN_SIGNING_KEY//\{rank\}/${cid}}"
      if [[ ! -f "${key_path}" ]]; then
        echo "[chain-agg] 生成缺失客户端签名私钥: ${key_path}"
        generate_signing_key_file "${key_path}"
        generated=$((generated + 1))
      fi
    done
  else
    if [[ ! -f "${CHAIN_SIGNING_KEY}" ]]; then
      echo "[chain-agg] 生成缺失签名私钥: ${CHAIN_SIGNING_KEY}"
      generate_signing_key_file "${CHAIN_SIGNING_KEY}"
      generated=1
    fi
  fi

  if [[ "${generated}" -gt 0 ]]; then
    echo "[chain-agg] 已补齐 ${generated} 个签名私钥"
  fi
}

train_cmd=(
  "${MPI_LAUNCHER}" "${MPI_ARGS[@]}" -n "${N_CLIENTS}"
  "${PYTHON_BIN}" run_exp.py
  --comm_backend chain
  --job_id "${JOB_ID}"
  --payload_dir "${PAYLOAD_DIR}"
  --result_path "${RESULT_DIR}"
  --zk_proof_dir "${PROOF_DIR}"
  --dataset "${DATASET}"
  --algorithm "${ALGORITHM}"
  --partition_type "${PARTITION_TYPE}"
  --private_model_type "${PRIVATE_MODEL}"
  --proxy_model_type "${PROXY_MODEL}"
  --optimizer "${OPTIMIZER}"
  --optimizer_type "${OPTIMIZER_TYPE}"
  --lr "${LR}"
  --dml_weight "${DML_WEIGHT}"
  --major_percent "${MAJOR_PERCENT}"
  --use_private_SGD "${USE_PRIVATE_SGD}"
  --noise_multiplier "${NOISE_MULTIPLIER}"
  --l2_norm_clip "${L2_NORM_CLIP}"
  --n_clients "${N_CLIENTS}"
  --n_rounds "${N_ROUNDS}"
  --n_epochs "${N_EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --n_client_data "${N_CLIENT_DATA}"
  --chain_use_ipfs "${CHAIN_USE_IPFS}"
  --encrypt_payloads "${ENCRYPT_PAYLOADS}"
  --chain_require_zk_verify "${CHAIN_REQUIRE_ZK_VERIFY}"
  --chain_verify_receipts "${RECEIPTS_PATH}"
  --chain_signing_key "${CHAIN_SIGNING_KEY}"
  --chain_require_signature "${CHAIN_REQUIRE_SIGNATURE}"
  --chain_gradient_timeout "${CHAIN_TIMEOUT}"
  --chain_gradient_poll_interval "${CHAIN_POLL_INTERVAL}"
  --chain_min_verified_clients "${CHAIN_MIN_VERIFIED_CLIENTS}"
  --reject_round_on_error "${REJECT_ROUND_ON_ERROR}"
  --seed "${SEED}"
  --verbose "${VERBOSE}"
  --malicious_clients "${MALICIOUS_CLIENTS}"
  --malicious_mode "${MALICIOUS_MODE}"
  --malicious_strength "${MALICIOUS_STRENGTH}"
  --label_flip_prob "${LABEL_FLIP_PROB}"
  --num_classes "${NUM_CLASSES}"
  --malicious_rounds_mode "${MALICIOUS_ROUNDS_MODE}"
  --malicious_rounds_ratio "${MALICIOUS_ROUNDS_RATIO}"
  --backdoor_target "${BACKDOOR_TARGET}"
  --backdoor_trigger_size "${BACKDOOR_TRIGGER_SIZE}"
  --backdoor_trigger_value "${BACKDOOR_TRIGGER_VALUE}"
  --track_backdoor_asr "${TRACK_BACKDOOR_ASR}"
  --ce_weight_priv "${CE_WEIGHT_PRIV}"
  --kl_weight_priv "${KL_WEIGHT_PRIV}"
  --mse_weight_priv "${MSE_WEIGHT_PRIV}"
  --ce_weight_proxy "${CE_WEIGHT_PROXY}"
  --kl_weight_proxy "${KL_WEIGHT_PROXY}"
  --mse_weight_proxy "${MSE_WEIGHT_PROXY}"
  --temperature "${TEMPERATURE}"
)

if [[ -n "${PRIVATE_MODEL_MAP}" ]]; then
  train_cmd+=(--private_model_map "${PRIVATE_MODEL_MAP}")
fi

TRAIN_PID=""
HARDHAT_NODE_PID=""
HARDHAT_NODE_LOG="${RESULT_DIR}/hardhat_node.log"
cleanup() {
  if [[ -n "${TRAIN_PID}" ]] && kill -0 "${TRAIN_PID}" >/dev/null 2>&1; then
    echo "[chain-agg] 终止训练进程 ${TRAIN_PID}"
    kill "${TRAIN_PID}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${HARDHAT_NODE_PID}" ]] && kill -0 "${HARDHAT_NODE_PID}" >/dev/null 2>&1; then
    echo "[chain-agg] 停止临时 Hardhat 节点 ${HARDHAT_NODE_PID}"
    kill "${HARDHAT_NODE_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

wait_for_requests() {
  local round_idx="$1"
  local req_dir="${PAYLOAD_DIR}/delegate_requests_${JOB_ID}/round_$(printf '%04d' "${round_idx}")"
  local start_ts timeout_s now_ts count
  start_ts="$(date +%s)"
  timeout_s="${CHAIN_TIMEOUT%.*}"
  if [[ -z "${timeout_s}" || "${timeout_s}" -le 0 ]]; then
    timeout_s=1800
  fi
  timeout_s=$((timeout_s * 2))

  while true; do
    if ! kill -0 "${TRAIN_PID}" >/dev/null 2>&1; then
      echo "[chain-agg] 训练进程已提前退出，停止等待 round=${round_idx}" >&2
      if [[ -f "${TRAIN_STDERR}" ]]; then
        echo "[chain-agg] train_stderr.log 最近 80 行：" >&2
        tail -n 80 "${TRAIN_STDERR}" >&2 || true
      fi
      return 1
    fi

    count=0
    if [[ -d "${req_dir}" ]]; then
      count=$(find "${req_dir}" -maxdepth 1 -type f -name 'client_*.json' | wc -l | tr -d ' ')
    fi

    if [[ "${count}" -ge "${ROUND_REQUIRED_CLIENTS}" ]]; then
      echo "[chain-agg] round=${round_idx} delegate 请求就绪: ${count}/${ROUND_REQUIRED_CLIENTS}"
      return 0
    fi

    now_ts="$(date +%s)"
    if (( now_ts - start_ts > timeout_s )); then
      echo "[chain-agg] 等待 round=${round_idx} delegate 请求超时（${count}/${ROUND_REQUIRED_CLIENTS}）: ${req_dir}" >&2
      return 1
    fi
    sleep "${CHAIN_POLL_INTERVAL}"
  done
}

build_round_required_files() {
  local round_idx="$1"
  local cid
  for ((cid=0; cid<N_CLIENTS; cid++)); do
    case "${RUST_PROOF_TYPE}" in
      training)
        cat <<EOF
${PROOF_DIR}/round_${round_idx}_client_${cid}_weights_old.json
${PROOF_DIR}/round_${round_idx}_client_${cid}_gradients.json
${PROOF_DIR}/round_${round_idx}_client_${cid}_weights_new.json
${PROOF_DIR}/round_${round_idx}_client_${cid}_training_witness.json
${PROOF_DIR}/round_${round_idx}_client_${cid}_training_witness_stage_spec.json
EOF
        ;;
      inference)
        cat <<EOF
${PROOF_DIR}/model_client${cid}_round${round_idx}.onnx
${PROOF_DIR}/inference_client${cid}_round${round_idx}.json
EOF
        ;;
      dp)
        cat <<EOF
${PROOF_DIR}/dp_client${cid}_round${round_idx}.json
EOF
        ;;
      mutual)
        cat <<EOF
${PROOF_DIR}/mutual_client${cid}_round${round_idx}.json
${PROOF_DIR}/round_${round_idx}_client_${cid}_training_witness.json
EOF
        ;;
      *)
        # 未知类型，不额外阻塞
        ;;
    esac
  done
}

wait_for_round_artifacts_stable() {
  local round_idx="$1"
  local start_ts timeout_s now_ts
  local prev_sig="" cur_sig="" stable_hits=0
  start_ts="$(date +%s)"
  timeout_s="${CHAIN_TIMEOUT%.*}"
  if [[ -z "${timeout_s}" || "${timeout_s}" -le 0 ]]; then
    timeout_s=1800
  fi

  while true; do
    local missing=0
    cur_sig=""
    while IFS= read -r f; do
      [[ -z "${f}" ]] && continue
      if [[ ! -f "${f}" ]]; then
        missing=$((missing + 1))
        continue
      fi
      # 使用 size + mtime(ns) 作为稳定性指纹
      cur_sig+=$(stat -c '%n|%s|%y' "${f}" 2>/dev/null || echo "${f}|missing")
      cur_sig+=$'\n'
    done < <(build_round_required_files "${round_idx}")

    if [[ "${missing}" -eq 0 && -n "${cur_sig}" ]]; then
      if [[ "${cur_sig}" == "${prev_sig}" ]]; then
        stable_hits=$((stable_hits + 1))
      else
        stable_hits=0
      fi
      prev_sig="${cur_sig}"
      if [[ "${stable_hits}" -ge 2 ]]; then
        echo "[chain-agg] round=${round_idx} 证明输入已稳定，开始 Rust prove"
        return 0
      fi
    fi

    if ! kill -0 "${TRAIN_PID}" >/dev/null 2>&1; then
      # 训练提前退出时，再给一次机会读取稳定文件（避免误判）
      if [[ "${missing}" -eq 0 && -n "${cur_sig}" ]]; then
        if [[ "${cur_sig}" == "${prev_sig}" ]]; then
          echo "[chain-agg] round=${round_idx} 训练已退出，但证明输入已稳定，继续 Rust prove"
          return 0
        fi
      fi
      echo "[chain-agg] 训练进程提前退出，且证明输入未稳定（round=${round_idx}）" >&2
      return 1
    fi

    now_ts="$(date +%s)"
    if (( now_ts - start_ts > timeout_s )); then
      echo "[chain-agg] 等待 round=${round_idx} 证明输入稳定超时" >&2
      return 1
    fi
    sleep 1
  done
}

proof_path_for_client_round() {
  local client_id="$1"
  local round_idx="$2"
  local -a candidates=()
  case "${RUST_PROOF_TYPE}" in
    training)
      candidates=(
        "${RUST_OUTPUT_DIR}/training_client${client_id}_round${round_idx}.proof"
        "${RUST_OUTPUT_DIR}/training_client${client_id}_round${round_idx}_training.proof"
        "${RUST_OUTPUT_DIR}/training_client${client_id}_round${round_idx}_training_enhanced.proof"
        "${RUST_OUTPUT_DIR}/round_${round_idx}_client_${client_id}.proof"
      )
      ;;
    inference)
      candidates=("${RUST_OUTPUT_DIR}/inference_client${client_id}_round${round_idx}.proof")
      ;;
    dp)
      candidates=("${RUST_OUTPUT_DIR}/dp_client${client_id}_round${round_idx}.proof")
      ;;
    mutual)
      candidates=("${RUST_OUTPUT_DIR}/mutual_client${client_id}_round${round_idx}.proof")
      ;;
    *)
      candidates=()
      ;;
  esac
  local c
  for c in "${candidates[@]}"; do
    if [[ -f "${c}" ]]; then
      echo "${c}"
      return 0
    fi
  done
  local found
  found="$(find "${RUST_OUTPUT_DIR}" -maxdepth 1 -type f -name "*client${client_id}_round${round_idx}*.proof" | sort | head -n 1 || true)"
  if [[ -n "${found}" ]]; then
    echo "${found}"
    return 0
  fi
  return 1
}

request_client_ids_for_round() {
  local round_idx="$1"
  local req_dir="${PAYLOAD_DIR}/delegate_requests_${JOB_ID}/round_$(printf '%04d' "${round_idx}")"
  if [[ ! -d "${req_dir}" ]]; then
    return 0
  fi
  local req base
  for req in "${req_dir}"/client_*.json; do
    [[ -f "${req}" ]] || continue
    base="$(basename "${req}")"
    if [[ "${base}" =~ ^client_([0-9]+)\.json$ ]]; then
      echo "$((10#${BASH_REMATCH[1]}))"
    fi
  done | sort -n
}

proof_params_path() {
  local proof_path="$1"
  "${PYTHON_BIN}" - "${proof_path}" <<'PY'
import json,sys
path=sys.argv[1]
try:
    raw=json.load(open(path,"r",encoding="utf-8"))
except Exception:
    print("")
    raise SystemExit(0)
val=raw.get("params") or (raw.get("source") or {}).get("params") or ""
print(str(val).strip())
PY
}

expand_aggregate_leaf_proofs() {
  local proof_path="$1"
  "${PYTHON_BIN}" - "${proof_path}" <<'PY'
import json, sys
path = sys.argv[1]
try:
    raw = json.load(open(path, "r", encoding="utf-8"))
except Exception:
    print(path)
    raise SystemExit(0)

if raw.get("proof_hex"):
    print(path)
    raise SystemExit(0)

stage_manifest = raw.get("stage_manifest")
stages = raw.get("stages")
manifest = None
if stage_manifest:
    try:
        manifest = json.load(open(stage_manifest, "r", encoding="utf-8"))
    except Exception:
        manifest = None
if manifest is None and isinstance(stages, list):
    manifest = {"stages": stages}
if manifest is None:
    print(path)
    raise SystemExit(0)

for stage in manifest.get("stages", []):
    proof = str(stage.get("proof_path") or "").strip()
    if proof:
        print(proof)
PY
}

run_rust_prove_for_one_client() {
  local round_idx="$1"
  local client_id="$2"
  local k="$3"
  local key_cache_dir="${RESULT_DIR}/rust_key_cache_round${round_idx}_client${client_id}"
  mkdir -p "${key_cache_dir}"
  if [[ -n "${RUST_FEATURES}" ]]; then
    PROXYZK_KEY_CACHE_DIR="${key_cache_dir}" \
    zk_run ACTION=prove PROOF_TYPE="${RUST_PROOF_TYPE}" \
      PROOF_DIR="${PROOF_DIR}" OUTPUT_DIR="${RUST_OUTPUT_DIR}" \
      N_CLIENTS=1 N_ROUNDS=1 CLIENT_START="${client_id}" ROUND_START="${round_idx}" \
      K="${k}" FEATURES="${RUST_FEATURES}" AUTO_COMPILE_BEFORE_PROVE=false
  else
    PROXYZK_KEY_CACHE_DIR="${key_cache_dir}" \
    zk_run ACTION=prove PROOF_TYPE="${RUST_PROOF_TYPE}" \
      PROOF_DIR="${PROOF_DIR}" OUTPUT_DIR="${RUST_OUTPUT_DIR}" \
      N_CLIENTS=1 N_ROUNDS=1 CLIENT_START="${client_id}" ROUND_START="${round_idx}" \
      K="${k}" AUTO_COMPILE_BEFORE_PROVE=false
  fi
}

run_rust_prove_for_round() {
  local round_idx="$1"
  local k="${RUST_K}"
  while [[ "${k}" -le "${RUST_K_MAX}" ]]; do
    echo "[chain-agg] [round=${round_idx}] Rust prove (${RUST_PROOF_TYPE}, k=${k}, parallel=${RUST_PROVE_PARALLELISM})..."
    local pattern
    pattern="$(proof_glob_for_round "${round_idx}")"
    find "${RUST_OUTPUT_DIR}" -maxdepth 1 -type f -name "${pattern}" -delete 2>/dev/null || true

    if [[ "${RUST_PROVE_PARALLELISM}" -le 1 ]]; then
      if [[ -n "${RUST_FEATURES}" ]]; then
        zk_run ACTION=prove PROOF_TYPE="${RUST_PROOF_TYPE}" \
          PROOF_DIR="${PROOF_DIR}" OUTPUT_DIR="${RUST_OUTPUT_DIR}" \
          N_CLIENTS="${N_CLIENTS}" N_ROUNDS=1 CLIENT_START=0 ROUND_START="${round_idx}" \
          K="${k}" FEATURES="${RUST_FEATURES}" AUTO_COMPILE_BEFORE_PROVE=false || true
      else
        zk_run ACTION=prove PROOF_TYPE="${RUST_PROOF_TYPE}" \
          PROOF_DIR="${PROOF_DIR}" OUTPUT_DIR="${RUST_OUTPUT_DIR}" \
          N_CLIENTS="${N_CLIENTS}" N_ROUNDS=1 CLIENT_START=0 ROUND_START="${round_idx}" \
          K="${k}" AUTO_COMPILE_BEFORE_PROVE=false || true
      fi
    else
      local fail_count=0
      local cid=0
      while [[ "${cid}" -lt "${N_CLIENTS}" ]]; do
        local -a pids=()
        local -a cids=()
        local -a logs=()
        local slot
        for ((slot=0; slot<RUST_PROVE_PARALLELISM && cid<N_CLIENTS; slot++)); do
          local log_file="${RESULT_DIR}/rust_prove_round${round_idx}_client${cid}_k${k}.log"
          echo "[chain-agg] [round=${round_idx}] 并行 prove: client=${cid} -> ${log_file}"
          (
            run_rust_prove_for_one_client "${round_idx}" "${cid}" "${k}"
          ) >"${log_file}" 2>&1 &
          pids+=("$!")
          cids+=("${cid}")
          logs+=("${log_file}")
          cid=$((cid + 1))
        done
        local i
        for i in "${!pids[@]}"; do
          if ! wait "${pids[$i]}"; then
            fail_count=$((fail_count + 1))
            echo "[chain-agg] [round=${round_idx}] client=${cids[$i]} prove 失败（日志: ${logs[$i]}）" >&2
          fi
        done
      done
      if [[ "${fail_count}" -gt 0 ]]; then
        echo "[chain-agg] [round=${round_idx}] 并行 prove 有 ${fail_count} 个客户端失败，继续按已生成 proof 统计"
      fi
    fi

    local proof_count
    proof_count=$(find "${RUST_OUTPUT_DIR}" -maxdepth 1 -type f -name "${pattern}" | wc -l | tr -d ' ')
    if [[ "${proof_count}" -ge "${ROUND_REQUIRED_CLIENTS}" ]]; then
      echo "[chain-agg] [round=${round_idx}] Rust prove 完成: ${proof_count} proofs (k=${k})"
      return 0
    fi
    echo "[chain-agg] [round=${round_idx}] k=${k} 证明数量不足: ${proof_count}/${ROUND_REQUIRED_CLIENTS}，重试更大 k"
    k=$((k + 1))
  done
  echo "[ERROR] [round=${round_idx}] Rust prove 失败：k=${RUST_K}..${RUST_K_MAX} 均未生成足够证明" >&2
  return 1
}

LAST_ROUND_ROOT_PROOF_PATH=""
LAST_ROUND_ROOT_AGG_PATH=""
LAST_ROUND_ROOT_PARAMS_PATH=""
LAST_ROUND_ROOT_K=""
LAST_ROUND_ROOT_INCLUDED_CLIENTS_PATH=""
build_round_root_proof_for_round() {
  local round_idx="$1"
  LAST_ROUND_ROOT_PROOF_PATH=""
  LAST_ROUND_ROOT_AGG_PATH=""
  LAST_ROUND_ROOT_PARAMS_PATH=""
  LAST_ROUND_ROOT_K=""
  LAST_ROUND_ROOT_INCLUDED_CLIENTS_PATH=""

  local -a request_clients=()
  while IFS= read -r cid; do
    [[ -n "${cid}" ]] && request_clients+=("${cid}")
  done < <(request_client_ids_for_round "${round_idx}")
  if [[ "${#request_clients[@]}" -lt 1 ]]; then
    echo "[ERROR] [round=${round_idx}] 未找到任何客户端请求，无法构建/回退轮次证明验证" >&2
    return 1
  fi

  local -a proofs=()
  local -a included_clients=()
  local cid proof
  for cid in "${request_clients[@]}"; do
    proof="$(proof_path_for_client_round "${cid}" "${round_idx}" || true)"
    if [[ -z "${proof}" || ! -f "${proof}" ]]; then
      echo "[chain-agg] [round=${round_idx}] 跳过无 proof 客户端: client=${cid}"
      continue
    fi
    local -a expanded=()
    mapfile -t expanded < <(expand_aggregate_leaf_proofs "${proof}")
    if [[ "${#expanded[@]}" -eq 0 ]]; then
      echo "[chain-agg] [round=${round_idx}] 跳过不可展开 proof 客户端: client=${cid}, proof=${proof}" >&2
      continue
    fi
    proofs+=("${expanded[@]}")
    included_clients+=("${cid}")
  done

  if [[ "${#included_clients[@]}" -lt "${ROUND_REQUIRED_CLIENTS}" ]]; then
    echo "[ERROR] [round=${round_idx}] 可用于门控验证的 proof 客户端不足: ${#included_clients[@]}/${ROUND_REQUIRED_CLIENTS}" >&2
    return 1
  fi

  local included_clients_json="${RUST_OUTPUT_DIR}/round_$(printf '%04d' "${round_idx}")_included_clients.json"
  {
    echo "{"
    echo "  \"round\": ${round_idx},"
    echo "  \"included_client_ids\": [$(IFS=,; echo "${included_clients[*]}")]"
    echo "}"
  } > "${included_clients_json}"
  LAST_ROUND_ROOT_INCLUDED_CLIENTS_PATH="${included_clients_json}"

  if [[ "${#included_clients[@]}" -lt 2 ]]; then
    echo "[chain-agg] [round=${round_idx}] 仅 ${#included_clients[@]} 个客户端 proof 可用，回退为逐客户端 verify-proof（不构建 round root）"
    return 0
  fi

  local params_path=""
  for cid in "${included_clients[@]}"; do
    proof="$(proof_path_for_client_round "${cid}" "${round_idx}" || true)"
    [[ -n "${proof}" ]] || continue
    params_path="$(proof_params_path "${proof}")"
    if [[ -n "${params_path}" && -f "${params_path}" ]]; then
      break
    fi
  done
  if [[ -z "${params_path}" || ! -f "${params_path}" ]]; then
    echo "[ERROR] [round=${round_idx}] 无法从 proof 解析有效 params 路径: ${params_path:-<empty>}" >&2
    return 1
  fi

  local agg_output="${RUST_OUTPUT_DIR}/round_$(printf '%04d' "${round_idx}")_recursive_root.aggregate.json"
  local root_output="${agg_output}.root.proof.json"
  local k="${RUST_ROUND_ROOT_K}"
  while [[ "${k}" -le "${RUST_ROUND_ROOT_K_MAX}" ]]; do
    rm -f "${agg_output}" "${root_output}" 2>/dev/null || true
    local -a cmd=("${PROXYZK_BIN}" aggregate --params "${params_path}" --k "${k}" --output "${agg_output}" --prove)
    for proof in "${proofs[@]}"; do
      cmd+=(--proof "${proof}")
    done
    echo "[chain-agg] [round=${round_idx}] 生成轮次根证明: clients=${#included_clients[@]}, leaves=${#proofs[@]}, k=${k}"
    if "${cmd[@]}"; then
      if [[ ! -f "${root_output}" ]]; then
        echo "[chain-agg] [round=${round_idx}] 聚合成功但未找到根证明文件，尝试更大 k"
      else
        if [[ "${RUST_ROUND_ROOT_VERIFY_LOCAL}" == "1" ]]; then
          echo "[chain-agg] [round=${round_idx}] 本地验证轮次根证明..."
          "${PROXYZK_BIN}" verify-aggregation-root --proof "${root_output}" --params "${params_path}" --k "${k}"
        fi
        LAST_ROUND_ROOT_PROOF_PATH="${root_output}"
        LAST_ROUND_ROOT_AGG_PATH="${agg_output}"
        LAST_ROUND_ROOT_PARAMS_PATH="${params_path}"
        LAST_ROUND_ROOT_K="${k}"
        echo "[chain-agg] [round=${round_idx}] ✅ 轮次根证明: ${root_output}"
        return 0
      fi
    fi
    k=$((k + 1))
  done
  echo "[ERROR] [round=${round_idx}] 轮次根证明生成失败：k=${RUST_ROUND_ROOT_K}..${RUST_ROUND_ROOT_K_MAX}" >&2
  return 1
}

run_rust_verify() {
  local output_dir="$1"
  local round_idx="${2:-}"
  local pattern="*.proof"
  if [[ -n "${round_idx}" ]]; then
    pattern="$(proof_glob_for_round "${round_idx}")"
  fi
  echo "[chain-agg] Rust verify(逐 proof): ${output_dir} (pattern=${pattern})"
  local proofs=()
  while IFS= read -r p; do
    proofs+=("${p}")
  done < <(find "${output_dir}" -maxdepth 1 -type f -name "${pattern}" | sort)
  if [[ "${#proofs[@]}" -eq 0 ]]; then
    echo "[ERROR] verify 阶段未找到 proof: ${output_dir}" >&2
    return 1
  fi

  local p
  for p in "${proofs[@]}"; do
    local twitness witness qmeta lmeta model
    local -a meta=()
    mapfile -t meta < <(
      "${PYTHON_BIN}" - "${p}" <<'PY'
import json,sys
proof=sys.argv[1]
try:
    raw=json.load(open(proof,"r",encoding="utf-8"))
except Exception:
    print("", "", "", "", "")
    raise SystemExit(0)
src=raw.get("source") or {}
def s(k):
    v=src.get(k,"")
    return str(v).strip() if v is not None else ""
vals=[
    s("training_witness"),
    s("witness"),
    s("quant_meta"),
    s("lookup_meta"),
    s("model"),
]
for item in vals:
    print(item)
PY
    )
    twitness="${meta[0]:-}"
    witness="${meta[1]:-}"
    qmeta="${meta[2]:-}"
    lmeta="${meta[3]:-}"
    model="${meta[4]:-}"
    local cmd=("${PROXYZK_BIN}" verify-proof --proof "${p}" --metrics-json)
    if [[ "${VERIFY_STRICT_VK_HASH}" == "1" ]]; then
      cmd+=(--strict-vk-hash)
    fi
    [[ -n "${twitness}" ]] && cmd+=(--training-witness "${twitness}")
    [[ -n "${witness}" ]] && cmd+=(--witness "${witness}")
    [[ -n "${qmeta}" ]] && cmd+=(--quant-meta "${qmeta}")
    [[ -n "${lmeta}" ]] && cmd+=(--lookup-meta "${lmeta}")
    [[ -n "${model}" ]] && cmd+=(--model "${model}")
    echo "[chain-agg] verify-proof: $(basename "${p}")"
    "${cmd[@]}"
  done
  echo "[chain-agg] Rust verify 完成: ${#proofs[@]} proofs"
}

run_rust_verify_from_requests() {
  local round_idx="$1"
  local req_dir="${PAYLOAD_DIR}/delegate_requests_${JOB_ID}/round_$(printf '%04d' "${round_idx}")"
  if [[ ! -d "${req_dir}" ]]; then
    echo "[ERROR] delegate request 目录不存在: ${req_dir}" >&2
    return 1
  fi
  local req
  for req in "${req_dir}"/client_*.json; do
    [[ -f "${req}" ]] || continue
    local cid proof twitness qmeta lmeta model
    local -a meta=()
    mapfile -t meta < <(
      "${PYTHON_BIN}" - "${req}" "${RUST_OUTPUT_DIR}" "${round_idx}" <<'PY'
import glob,json,sys
req_path,proof_dir,round_idx=sys.argv[1],sys.argv[2],int(sys.argv[3])
req=json.load(open(req_path,"r",encoding="utf-8"))
st=req.get("statement") or {}
cid=int(st.get("client_id",-1))
arts=req.get("artifacts") or {}
proof=""
for c in [
    f"{proof_dir}/training_client{cid}_round{round_idx}.proof",
    f"{proof_dir}/training_client{cid}_round{round_idx}_training.proof",
    f"{proof_dir}/training_client{cid}_round{round_idx}_training_enhanced.proof",
]:
    if glob.glob(c):
        proof=c
        break
if not proof:
    cand=sorted(glob.glob(f"{proof_dir}/*client{cid}_round{round_idx}*.proof"))
    proof=cand[0] if cand else ""
def s(k):
    v=arts.get(k,"")
    return str(v).strip() if v is not None else ""
vals=[
    str(cid),
    proof,
    s("training_witness"),
    s("quant_meta"),
    s("relu_table_meta"),
    s("model_path"),
]
for item in vals:
    print(item)
PY
    )
    cid="${meta[0]:-}"
    proof="${meta[1]:-}"
    twitness="${meta[2]:-}"
    qmeta="${meta[3]:-}"
    lmeta="${meta[4]:-}"
    model="${meta[5]:-}"
    if [[ -z "${proof}" || ! -f "${proof}" ]]; then
      echo "[ERROR] round=${round_idx} client=${cid} proof 不存在，无法校验" >&2
      return 1
    fi
    local cmd=("${PROXYZK_BIN}" verify-proof --proof "${proof}" --metrics-json)
    if [[ "${VERIFY_STRICT_VK_HASH}" == "1" ]]; then
      cmd+=(--strict-vk-hash)
    fi
    [[ -n "${twitness}" ]] && cmd+=(--training-witness "${twitness}")
    [[ -n "${qmeta}" ]] && cmd+=(--quant-meta "${qmeta}")
    [[ -n "${lmeta}" ]] && cmd+=(--lookup-meta "${lmeta}")
    [[ -n "${model}" ]] && cmd+=(--model "${model}")
    echo "[chain-agg] verify-proof(req): client=${cid}, round=${round_idx}"
    "${cmd[@]}"
  done
}

run_delegate_worker() {
  local round_idx="$1"
  local verify_proof_mode="${2:-${DELEGATE_VERIFY_PROOF}}"
  local round_root_proof_path="${3:-}"
  local round_root_included_clients_path="${4:-}"
  local cmd=(
    "${PYTHON_BIN}" scripts/delegate_prover_worker.py
    --payload-dir "${PAYLOAD_DIR}"
    --job-id "${JOB_ID}"
    --round "${round_idx}"
    --receipts-out "${RECEIPTS_PATH}"
  )
  if [[ "${verify_proof_mode}" == "1" ]]; then
    cmd+=(
      --verify-proof
      --proof-dir "${RUST_OUTPUT_DIR}"
      --proxyzk-bin "${PROXYZK_BIN}"
    )
    if [[ -n "${round_root_proof_path}" ]]; then
      cmd+=(--round-root-proof "${round_root_proof_path}")
      if [[ -n "${round_root_included_clients_path}" ]]; then
        cmd+=(--round-root-included-clients "${round_root_included_clients_path}")
      fi
    fi
  fi
  if [[ "${VERIFY_STRICT_VK_HASH}" == "1" ]]; then
    cmd+=(--strict-vk-hash)
  fi
  if [[ "${DELEGATE_STRICT}" == "1" ]]; then
    cmd+=(--strict)
  fi
  if [[ "${DELEGATE_REQUIRE_SIGNATURE}" == "1" ]]; then
    cmd+=(--require-signature)
  fi
  if [[ "${DELEGATE_REQUIRE_GRADIENT_HASH}" == "1" ]]; then
    cmd+=(--require-gradient-hash)
  fi
  echo "[chain-agg] 执行 delegate worker (round=${round_idx}, verify_proof=${verify_proof_mode}${round_root_proof_path:+, round_root=$(basename "${round_root_proof_path}")})..."
  "${cmd[@]}"
}

resolve_mailbox_address() {
  if [[ -n "${MAILBOX_ADDRESS}" ]]; then
    echo "${MAILBOX_ADDRESS}"
    return
  fi
  if [[ -f "${DEPLOYMENT_JSON}" ]]; then
    local addr
    addr="$("${PYTHON_BIN}" - "${DEPLOYMENT_JSON}" <<'PY'
import json,sys
try:
    data=json.load(open(sys.argv[1], "r", encoding="utf-8"))
    print(str(data.get("address","")).strip())
except Exception:
    print("")
PY
)"
    if [[ -n "${addr}" ]]; then
      echo "${addr}"
      return
    fi
  fi
  echo ""
}

deploy_mailbox_if_needed() {
  local addr
  addr="$(resolve_mailbox_address)"
  if [[ -n "${addr}" ]]; then
    echo "${addr}"
    return
  fi
  if [[ "${DEPLOY_MAILBOX_IF_MISSING}" != "1" ]]; then
    echo ""
    return
  fi
  echo "[chain-agg] 未找到 FLMailbox 地址，自动部署到 network=${CHAIN_NETWORK} ..." >&2
  (
    cd "${BLOCKCHAIN_DIR}" && \
    "${NPM_BIN}" hardhat run scripts/deploy.js --network "${CHAIN_NETWORK}"
  ) >&2
  addr="$(resolve_mailbox_address)"
  echo "${addr}"
}

rpc_url_for_network() {
  case "${CHAIN_NETWORK}" in
    localhost|anvil)
      echo "${CHAIN_RPC_URL:-http://127.0.0.1:8545}"
      ;;
    *)
      echo ""
      ;;
  esac
}

rpc_is_ready() {
  local rpc_url="$1"
  [[ -z "${rpc_url}" ]] && return 1
  "${PYTHON_BIN}" - "${rpc_url}" <<'PY'
import json, sys, urllib.request

url = sys.argv[1]
payload = b'{"jsonrpc":"2.0","method":"eth_chainId","params":[],"id":1}'
req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=2) as resp:
        data = json.loads(resp.read().decode("utf-8", "ignore"))
    ok = isinstance(data, dict) and bool(data.get("result"))
except Exception:
    ok = False
raise SystemExit(0 if ok else 1)
PY
}

ensure_local_rpc_ready() {
  local rpc_url
  rpc_url="$(rpc_url_for_network)"
  [[ -z "${rpc_url}" ]] && return 0

  if rpc_is_ready "${rpc_url}"; then
    echo "[chain-agg] 检测到本地 RPC 已就绪: ${rpc_url}"
    return 0
  fi

  echo "[chain-agg] 未检测到本地 RPC(${rpc_url})，自动启动临时 Hardhat 节点..."
  (
    cd "${BLOCKCHAIN_DIR}" && \
    HALO2_EVM_SAFE_VERIFIER="${HALO2_EVM_SAFE_VERIFIER}" \
    "${NPM_BIN}" hardhat node >"${HARDHAT_NODE_LOG}" 2>&1
  ) &
  HARDHAT_NODE_PID=$!

  local i
  for i in $(seq 1 40); do
    if rpc_is_ready "${rpc_url}"; then
      echo "[chain-agg] 临时 Hardhat 节点已启动: pid=${HARDHAT_NODE_PID}"
      return 0
    fi
    if ! kill -0 "${HARDHAT_NODE_PID}" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  echo "[ERROR] 本地 RPC 未就绪，且临时 Hardhat 节点启动失败。日志: ${HARDHAT_NODE_LOG}" >&2
  return 1
}

post_summary_onchain() {
  if [[ "${ONCHAIN_WRITE_RESULT}" != "1" ]]; then
    echo "[chain-agg] 跳过合约写入（ONCHAIN_WRITE_RESULT=0）"
    return
  fi
  if [[ ! -f "${FINAL_SUMMARY_JSON}" ]]; then
    echo "[ERROR] 最终摘要不存在: ${FINAL_SUMMARY_JSON}" >&2
    exit 1
  fi

  ensure_local_rpc_ready

  local mailbox_addr
  mailbox_addr="$(deploy_mailbox_if_needed)"
  if [[ -z "${mailbox_addr}" ]]; then
    echo "[ERROR] 未能获取 FLMailbox 地址（请设置 MAILBOX_ADDRESS 或启用自动部署）" >&2
    exit 1
  fi

  local digest uri round_id
  digest="0x$(sha256sum "${FINAL_SUMMARY_JSON}" | awk '{print $1}')"
  uri="${ONCHAIN_URI_PREFIX}${FINAL_SUMMARY_JSON}"
  if [[ -z "${ONCHAIN_ROUND_ID}" ]]; then
    round_id="$((N_ROUNDS - 1))"
  else
    round_id="${ONCHAIN_ROUND_ID}"
  fi

  echo "[chain-agg] 写入 FLMailbox: addr=${mailbox_addr}, round=${round_id}"
  (
    cd "${BLOCKCHAIN_DIR}" && \
    FL_MAILBOX_ADDRESS="${mailbox_addr}" \
    FL_ROUND_ID="${round_id}" \
    FL_FROM_ID="${ONCHAIN_FROM_ID}" \
    FL_TO_ID="${ONCHAIN_TO_ID}" \
    FL_DIGEST="${digest}" \
    FL_URI="${uri}" \
    "${NPM_BIN}" hardhat run scripts/post_mailbox_update.js --network "${CHAIN_NETWORK}"
  ) 2>&1 | tee "${ONCHAIN_POST_RESULT_JSON}"
}

run_round_root_onchain_verify() {
  local round_idx="$1"
  local params_path="$2"
  local agg_path="$3"
  local out_dir="${RESULT_DIR}/onchain_verify/round_$(printf '%04d' "${round_idx}")"
  local bundle_path="${out_dir}/onchain_bundle.json"
  local result_json="${out_dir}/verify_result.json"
  mkdir -p "${out_dir}"

  if [[ ! -x "${PROXYZK_ONCHAIN_BIN}" ]]; then
    echo "[ERROR] 链上导出二进制不存在或不可执行: ${PROXYZK_ONCHAIN_BIN}" >&2
    return 1
  fi

  echo "[chain-agg] [round=${round_idx}] 导出 EVM verifier/calldata ..."
  "${PROXYZK_ONCHAIN_BIN}" export-onchain-evm \
    --params "${params_path}" \
    --aggregate "${agg_path}" \
    --out-dir "${out_dir}"

  if [[ ! -f "${bundle_path}" ]]; then
    echo "[ERROR] [round=${round_idx}] onchain bundle 未生成: ${bundle_path}" >&2
    return 1
  fi

  ensure_local_rpc_ready

  echo "[chain-agg] [round=${round_idx}] 执行链上 verifier 调用 ..."
  (
    cd "${BLOCKCHAIN_DIR}" && \
    HARDHAT_NETWORK="${CHAIN_NETWORK}" \
    HALO2_EVM_SAFE_VERIFIER="${HALO2_EVM_SAFE_VERIFIER}" \
    ONCHAIN_BUNDLE_PATH="${bundle_path}" \
    ONCHAIN_VERIFY_RESULT_JSON="${result_json}" \
    ONCHAIN_VERIFY_MODE="${ONCHAIN_VERIFY_MODE}" \
    ONCHAIN_VERIFY_GAS_LIMIT="${ONCHAIN_VERIFY_GAS_LIMIT}" \
    node scripts/verify_agg_root.js
  )
}

echo "[chain-agg] 检查/编译 proxyzk ..."
ensure_proxyzk_binary
echo "[chain-agg] 检查客户端签名私钥 ..."
ensure_signing_keys
echo "[chain-agg] MPI 预检查 ..."
check_mpi_runtime

echo "[chain-agg] 启动训练..."
PROXYZK_WITNESS_MODE=proxyzk \
PROXYZK_PROOF_DIR="${PROXYZK_EXPORT_DIR}" \
PROXYZK_ENABLE_PATCH_INPUTS=0 \
PROXYZK_PATCH_INPUTS=0 \
"${train_cmd[@]}" >"${TRAIN_STDOUT}" 2>"${TRAIN_STDERR}" &
TRAIN_PID=$!

for ((r=0; r<N_ROUNDS; r++)); do
  wait_for_requests "${r}"
  # 仅在本轮需要消费证明输入（Rust prove 或 delegate verify-proof）时再等待稳定，
  # 否则在“无证明快速对照”模式会出现不必要阻塞甚至超时。
  if [[ "${RUST_PROVE_VERIFY_EACH_ROUND}" == "1" || "${DELEGATE_VERIFY_PROOF}" == "1" ]]; then
    wait_for_round_artifacts_stable "${r}"
  fi

  delegate_verify_mode="${DELEGATE_VERIFY_PROOF}"
  delegate_round_root_proof=""
  delegate_round_root_included_clients=""

  if [[ "${RUST_PROVE_VERIFY_EACH_ROUND}" == "1" ]]; then
    run_rust_prove_for_round "${r}"
    if [[ "${ROUND_ROOT_ONLY_ENABLED}" == "1" ]]; then
      build_round_root_proof_for_round "${r}"
      delegate_round_root_proof="${LAST_ROUND_ROOT_PROOF_PATH}"
      delegate_round_root_included_clients="${LAST_ROUND_ROOT_INCLUDED_CLIENTS_PATH}"
      if [[ -n "${delegate_round_root_proof}" && ! -f "${delegate_round_root_proof}" ]]; then
        echo "[ERROR] [round=${r}] 轮次根证明路径无效，拒绝聚合" >&2
        exit 1
      fi
      if [[ -n "${delegate_round_root_proof}" && "${CHAIN_VERIFY_ROOT_ONCHAIN}" == "1" ]]; then
        if ! run_round_root_onchain_verify "${r}" "${LAST_ROUND_ROOT_PARAMS_PATH}" "${LAST_ROUND_ROOT_AGG_PATH}"; then
          echo "[chain-agg] [round=${r}] ❌ 链上 root verifier 失败" >&2
          if [[ "${CHAIN_REQUIRE_ROOT_ONCHAIN}" == "1" ]]; then
            exit 1
          fi
        fi
      elif [[ -z "${delegate_round_root_proof}" ]]; then
        echo "[chain-agg] [round=${r}] round root 已回退为逐客户端 verify-proof"
      fi
      delegate_verify_mode=1
    elif [[ "${RUST_VERIFY_EACH_ROUND}" == "1" ]]; then
      run_rust_verify "${RUST_OUTPUT_DIR}" "${r}"
    fi
  fi

  run_delegate_worker "${r}" "${delegate_verify_mode}" "${delegate_round_root_proof}" "${delegate_round_root_included_clients}"
done

wait "${TRAIN_PID}"
TRAIN_RC=$?
TRAIN_PID=""

if [[ "${TRAIN_RC}" -ne 0 ]]; then
  echo "[chain-agg] 训练失败，exit=${TRAIN_RC}" >&2
  echo "[chain-agg] 查看日志: ${TRAIN_STDOUT} / ${TRAIN_STDERR}" >&2
  exit "${TRAIN_RC}"
fi

if [[ "${RUST_POST_TRAIN_PROVE_VERIFY}" == "1" ]]; then
  echo "[chain-agg] 训练后执行全量 Rust prove/verify ..."
  k="${RUST_K}"
  post_ok=0
  while [[ "${k}" -le "${RUST_K_MAX}" ]]; do
    rm -f "${RUST_POST_OUTPUT_DIR}"/*.proof 2>/dev/null || true
    if [[ -n "${RUST_FEATURES}" ]]; then
      zk_run ACTION=prove PROOF_TYPE="${RUST_PROOF_TYPE}" \
        PROOF_DIR="${PROOF_DIR}" OUTPUT_DIR="${RUST_POST_OUTPUT_DIR}" \
        N_CLIENTS="${N_CLIENTS}" N_ROUNDS="${N_ROUNDS}" CLIENT_START=0 ROUND_START=0 \
        K="${k}" FEATURES="${RUST_FEATURES}" AUTO_COMPILE_BEFORE_PROVE=false || true
    else
      zk_run ACTION=prove PROOF_TYPE="${RUST_PROOF_TYPE}" \
        PROOF_DIR="${PROOF_DIR}" OUTPUT_DIR="${RUST_POST_OUTPUT_DIR}" \
        N_CLIENTS="${N_CLIENTS}" N_ROUNDS="${N_ROUNDS}" CLIENT_START=0 ROUND_START=0 \
        K="${k}" AUTO_COMPILE_BEFORE_PROVE=false || true
    fi
    need=$((N_CLIENTS * N_ROUNDS))
    pattern="$(proof_glob_all_rounds)"
    got=$(find "${RUST_POST_OUTPUT_DIR}" -maxdepth 1 -type f -name "${pattern}" | wc -l | tr -d ' ')
    if [[ "${got}" -ge "${need}" ]]; then
      post_ok=1
      echo "[chain-agg] 全量 prove 完成: ${got}/${need} (k=${k})"
      break
    fi
    echo "[chain-agg] 全量 prove k=${k} 不足: ${got}/${need}，重试更大 k"
    k=$((k + 1))
  done
  if [[ "${post_ok}" -ne 1 ]]; then
    echo "[ERROR] 全量 Rust prove 失败：k=${RUST_K}..${RUST_K_MAX} 均未生成足够证明" >&2
    exit 1
  fi
  run_rust_verify "${RUST_POST_OUTPUT_DIR}"
fi

echo "[chain-agg] 本地最终校验..."
"${PYTHON_BIN}" - "${RECEIPTS_PATH}" "${PAYLOAD_DIR}" "${JOB_ID}" "${N_ROUNDS}" "${CHAIN_MIN_VERIFIED_CLIENTS}" "${N_CLIENTS}" "${FINAL_SUMMARY_JSON}" <<'PY'
import json
import sys
from pathlib import Path

receipts_path = Path(sys.argv[1])
payload_dir = Path(sys.argv[2])
job_id = sys.argv[3]
n_rounds = int(sys.argv[4])
min_verified = int(sys.argv[5])
n_clients = int(sys.argv[6])
out_path = Path(sys.argv[7])

if not receipts_path.exists():
    raise SystemExit(f"[verify] 验真回执不存在: {receipts_path}")

root = json.loads(receipts_path.read_text(encoding="utf-8"))
rounds_obj = root.get("rounds", {})
if not isinstance(rounds_obj, dict):
    raise SystemExit("[verify] receipts 缺少 rounds 字段")

grad_root = payload_dir / f"gradient_broadcast_{job_id}"
summary = []

for r in range(n_rounds):
    key = f"round_{r}"
    row = rounds_obj.get(key)
    if not isinstance(row, dict):
        raise SystemExit(f"[verify] 缺少 {key} 的验真结果")
    verified = []
    for cid, info in row.items():
        ok = bool(info.get("verified", False)) if isinstance(info, dict) else bool(info)
        if ok:
            verified.append(int(cid))
    if len(verified) < min_verified:
        raise SystemExit(
            f"[verify] {key} 通过验真客户端不足: {len(verified)} < {min_verified}"
        )

    root_proof_paths = []
    for _, info in row.items():
        if not isinstance(info, dict):
            continue
        pchk = info.get("proof_check") or {}
        if not isinstance(pchk, dict):
            continue
        if str(pchk.get("mode", "")).strip() == "round_root":
            p = str(pchk.get("proof_path", "")).strip()
            if p:
                root_proof_paths.append(p)
    root_proof_paths = sorted(set(root_proof_paths))

    avg_path = grad_root / f"average_round_{r:04d}.json"
    grads = []
    if n_clients > 1:
        if not avg_path.exists():
            raise SystemExit(f"[verify] 缺少平均梯度文件: {avg_path}")
        avg_payload = json.loads(avg_path.read_text(encoding="utf-8"))
        grads = avg_payload.get("gradients", [])
        if not isinstance(grads, list) or len(grads) == 0:
            raise SystemExit(f"[verify] 平均梯度为空: {avg_path}")

    summary.append({
        "round": r,
        "verified_clients": sorted(verified),
        "round_root_proof": root_proof_paths[0] if len(root_proof_paths) == 1 else (root_proof_paths or None),
        "avg_gradient_len": len(grads) if isinstance(grads, list) else 0,
        "avg_file": str(avg_path) if avg_path.exists() else None,
    })

payload = {
    "status": "ok",
    "receipts": str(receipts_path),
    "rounds": summary
}
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(payload, ensure_ascii=False, indent=2))
PY

post_summary_onchain

echo "[chain-agg] ✅ 完成。"
echo "[chain-agg] 日志:"
echo "  - ${TRAIN_STDOUT}"
echo "  - ${TRAIN_STDERR}"
echo "  - ${FINAL_SUMMARY_JSON}"
if [[ -f "${ONCHAIN_POST_RESULT_JSON}" ]]; then
  echo "  - ${ONCHAIN_POST_RESULT_JSON}"
fi
