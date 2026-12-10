#!/bin/bash
# ProxyZK 证明生成脚本 - 支持递归默克尔树聚合
# 修复版：自动检测ONNX模型文件，支持多种参数传递方式 + 时间统计 + 日志存储 + 递归聚合

set -e

# 解析命令行参数（支持 KEY=VALUE 格式）
for arg in "$@"; do
    if [[ $arg =~ ^([A-Z_]+)=(.+)$ ]]; then
        export "${BASH_REMATCH[1]}"="${BASH_REMATCH[2]}"
    fi
done

# 自动检测脚本所在目录，必要时可通过环境变量 PROJECT_ROOT_OVERRIDE 手动覆盖
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -n "${PROJECT_ROOT_OVERRIDE:-}" ]; then
    PROJECT_ROOT="$PROJECT_ROOT_OVERRIDE"
else
    PROJECT_ROOT="$SCRIPT_DIR"
fi
REPO_ROOT="$(cd "$PROJECT_ROOT/.." && pwd)"

PATCH_INDEX_FILE="${PATCH_INDEX_FILE:-${PATCH_INDEX:-}}"
PATCH_BOOL_RE='^(1|true|yes|on)$'

# 设置必需的路径和参数
: "${BIN:=${PROJECT_ROOT}/target/release/proxyzk}"  # 可被自动探测覆盖
: "${PROOF_DIR:=${PROJECT_ROOT}/proof}"  # 输入证明文件的路径（可自动探测）
: "${OUTPUT_DIR:=${PROJECT_ROOT}/proofs}"  # 输出证明文件的路径
: "${LOG_DIR:=${PROJECT_ROOT}/logs}"  # 日志文件路径
: "${LOG_FILE:=${LOG_DIR}/zk_run_$(date +%Y%m%d_%H%M%S).log}"  # 日志文件名
: "${PROXYZK_KEY_CACHE_DIR:=${PROJECT_ROOT}/key_cache}"  # 磁盘 key-cache（用于 verify-only/跨进程复用 vk/pk）
: "${ENABLE_LOG:=true}"  # 启用日志
: "${LOG_LEVEL:=INFO}"  # 日志级别
: "${MAX_LOG_FILES:=10}"  # 最大日志文件数量
: "${ACTION:=help}"  # 默认操作
: "${FEATURES:=}"    # 可选: Rust 特性，如 with_rust_kzg
: "${PROOF_TYPE:=training}"  # 默认证明类型
: "${PREFER_PROXY_PROOF:=true}"  # inference 证明时优先寻找 proxy witness 目录
: "${N_CLIENTS:=45}"  # 默认客户端数
: "${N_ROUNDS:=20}"  # 默认训练轮次
: "${DEFAULT_INFERENCE_K:=14}"
if [ -z "${K+x}" ]; then
    K_WAS_USER_SET=false
else
    K_WAS_USER_SET=true
fi
: "${K:=14}"  # 电路大小（增强训练电路至少需要k≈17）
: "${K_OVERRIDE:=}"  # 若设置则覆盖全局k
: "${PARAMS_FILE:=${PROJECT_ROOT}/params/trusted_setup.bin}"
: "${PARAMS_AUTO_SUFFIX:=true}"
: "${PROXYZK_STAGE_ROW_SCALE:=1.5}"
: "${PROXYZK_STAGE_ROW_OVERHEAD:=4096}"
: "${PROXYZK_STAGE_ROW_MIN:=4096}"
: "${AUTO_INFERENCE_K_MIN:=${DEFAULT_INFERENCE_K}}"
: "${AUTO_INFERENCE_K_ALLOW_DOWNGRADE:=true}"

proof_type_lower="$(echo "${PROOF_TYPE:-}" | tr '[:upper:]' '[:lower:]')"
if [ "$K_WAS_USER_SET" = false ] && [ -z "$K_OVERRIDE" ] && [ "$proof_type_lower" = "inference" ]; then
    K="$DEFAULT_INFERENCE_K"
fi

# 兼容旧环境变量：若显式设置了 K_OVERRIDE，则覆盖 K
if [ -n "$K_OVERRIDE" ]; then
    K="$K_OVERRIDE"
    export K
fi
: "${ENABLE_AGGREGATION:=false}"  # 默认不启用聚合
: "${AGGREGATION_PATTERN:=*.proof}"  # 默认聚合文件匹配模式
# 聚合模式：auto(默认，满足条件自动加 --full-recursive) / true(强制) / false(禁用，走 hash-tree)
: "${AGGREGATION_FULL_RECURSIVE:=auto}"
: "${CLIENT_START:=0}"
: "${ROUND_START:=0}"
: "${FORCE_ENHANCED:=false}"
: "${DISABLE_ENHANCED:=false}"
: "${DISABLE_DP:=false}"
: "${FILTER_CONSTRAINT_LOGS:=true}"
: "${RUN_DP_TESTS:=true}"
: "${AUTO_COMPILE_BEFORE_PROVE:=true}"
# 固定 k 的默认策略：遇到 NotEnoughRows 优先重切 StageSpec，而非自动升 k
: "${AUTO_SCALE_INFERENCE_K:=false}"
: "${MAX_AUTO_INFERENCE_K:=18}"
: "${AUTO_DETECT_TRAINING_INPUTS:=true}"
: "${AUTO_REPAIR_INFERENCE_WITNESS:=true}"
# 记录用户是否显式设置量化/权重缩放；用于在不同 proof_type 下选择“安全默认值”
if [ -z "${PROXYZK_QUANT_SCALE+x}" ]; then
    PROXYZK_QUANT_SCALE_USER_SET=false
else
    PROXYZK_QUANT_SCALE_USER_SET=true
fi
if [ -z "${PROXYZK_WEIGHT_SCALE+x}" ]; then
    PROXYZK_WEIGHT_SCALE_USER_SET=false
else
    PROXYZK_WEIGHT_SCALE_USER_SET=true
fi

# 保持旧默认：非推理场景仍默认 1024；推理场景会在 generate_inference_proof 中按需覆盖为 256。
: "${PROXYZK_QUANT_SCALE:=1024}"
# 权重缩放默认留空（Rust 端默认值可能随版本变化）；各 proof_type 会在调用时按需注入。
: "${PROXYZK_WEIGHT_SCALE:=}"
: "${INFERENCE_STAGE_CHUNK:=3}"
: "${INFERENCE_STAGE_BOUNDARIES:=}"
: "${INFERENCE_STAGE_EACH_LAYER:=false}"
: "${INFERENCE_FORCE_EACH_LAYER:=false}"
: "${PROXYZK_STAGE_SPEC_MODE:=chunk}"
export PROXYZK_STAGE_SPEC_MODE
if [ -z "${INFERENCE_PATCH_PER_LAYER+x}" ]; then
    INFERENCE_PATCH_PER_LAYER_USER_SET=false
else
    INFERENCE_PATCH_PER_LAYER_USER_SET=true
fi
: "${INFERENCE_PATCH_PER_LAYER:=false}"
# 是否自动探测并附加 patch_index（默认关闭，避免在未明确需求时产生 90+ stage 的 patch/tile 证明）。
: "${INFERENCE_AUTO_PATCH_INDEX:=false}"
# tile 默认关闭（需要时再显式开启 / 或由自动重试逻辑开启）
if [ -z "${INFERENCE_STAGE_USE_TILES+x}" ]; then
    INFERENCE_STAGE_USE_TILES_USER_SET=false
else
    INFERENCE_STAGE_USE_TILES_USER_SET=true
fi
: "${INFERENCE_STAGE_USE_TILES:=false}"
: "${PROXYZK_STAGE_USE_TILES:=0}"
: "${PROXYZK_STAGE_AUTO_TILE:=0}"

# 统一启用磁盘 key-cache：支持
# - “每 stage 独立子进程 prove” 时复用 vk/pk（否则每个子进程都会 keygen）
# - ACTION=verify 的 verify-only（无需 witness；论文中独立 verifier 计时）
export PROXYZK_KEY_CACHE_DIR
mkdir -p "${PROXYZK_KEY_CACHE_DIR}"
: "${PROXYZK_STAGE_TILE_ROW_CHUNK:=8}"
: "${PROXYZK_STAGE_TILE_COL_CHUNK:=8}"
: "${PROXYZK_STAGE_TILE_LIMIT:=512}"
: "${PROXYZK_STAGE_TILE_DISABLE_THRESHOLD:=100000000}"
: "${PROXYZK_STAGE_FORCE_SYNTH_TILE:=0}"

# 这些开关需要传递给子进程（stage-spec / inference），否则 Rust/Python 端会按默认值开启 tile。
export INFERENCE_STAGE_USE_TILES
export PROXYZK_STAGE_USE_TILES
export PROXYZK_STAGE_AUTO_TILE
export PROXYZK_STAGE_TILE_ROW_CHUNK
export PROXYZK_STAGE_TILE_COL_CHUNK
export PROXYZK_STAGE_TILE_LIMIT
export PROXYZK_STAGE_TILE_DISABLE_THRESHOLD
export PROXYZK_STAGE_FORCE_SYNTH_TILE
: "${INFERENCE_USE_NOVA:=false}"
: "${INFERENCE_USE_RECURSIVE:=false}"
: "${INFERENCE_AUTO_SAFE_CHUNK:=true}"
: "${INFERENCE_SAFE_CHUNK_SIZE:=4}"
: "${INFERENCE_THREAD_CAP:=8}"
: "${INFERENCE_STRIP_DEBUG:=true}"
: "${INFERENCE_STAGE_K_LIST:=}"
: "${INFERENCE_STAGE_SPEC_MULTI:=auto}"
: "${INFERENCE_DYNAMIC_STAGE_SPLIT:=true}"
: "${INFERENCE_DYNAMIC_STAGE_MAX_RETRY:=4}"
: "${INFERENCE_AUTO_TILE_RETRY:=true}"
: "${INFERENCE_STRIP_TILES:=false}"
: "${INFERENCE_STAGE_MAX_K:=}"
: "${INFERENCE_STAGE_FORCE_REBUILD:=false}"
: "${INFERENCE_STAGE_PURGE_CACHE_ON_REBUILD:=true}"
: "${INFERENCE_STAGE_SPEC_BACKEND:=auto}"
: "${TRAINING_STAGE_SPEC_ENABLED:=true}"
: "${TRAINING_STAGE_SPEC_AUTO_EMIT:=true}"
: "${TRAINING_STAGE_SPEC_PATH:=}"
: "${TRAINING_STAGE_CHUNK:=}"
: "${TRAINING_STAGE_USE_TILES:=auto}"
: "${TRAINING_SAFE_CHUNK_SIZE:=4}"
: "${TRAINING_FORCE_EACH_LAYER:=false}"
: "${TRAINING_PATCH_PER_LAYER:=true}"
: "${MUTUAL_PREFER_ENHANCED:=true}"      # 优先使用 mutual_enhanced（需要 training_witness）
: "${MUTUAL_REQUIRE_ENHANCED:=false}"    # 若为 true，则缺少 training_witness 时直接失败
: "${MUTUAL_FALLBACK_BASIC:=false}"      # enhanced 失败时是否自动回退 mutual_basic
: "${PROXYZK_MUTUAL_KL_NORMALIZE:=0}"
: "${PARAMS_FILE_TEMPLATE:=${PARAMS_FILE}}"

INFERENCE_STAGE_K_VALUES=()
if [ -n "${INFERENCE_STAGE_K_LIST//[[:space:]]/}" ]; then
    IFS=',' read -r -a __stage_k_entries <<< "$INFERENCE_STAGE_K_LIST"
    for __stage_k in "${__stage_k_entries[@]}"; do
        __stage_k="$(echo "$__stage_k" | tr -d '[:space:]')"
        if [[ "$__stage_k" =~ ^[0-9]+$ ]]; then
            INFERENCE_STAGE_K_VALUES+=("$__stage_k")
        fi
    done
    unset __stage_k __stage_k_entries
fi

derive_params_path_for_k() {
    local k_value="$1"
    local template="${PARAMS_FILE_TEMPLATE:-$PARAMS_FILE}"
    local flag
    flag=$(echo "${PARAMS_AUTO_SUFFIX:-true}" | tr '[:upper:]' '[:lower:]')
    if [[ "$flag" =~ ^(false|0|no)$ ]]; then
        echo "$template"
        return
    fi
    if [[ "$template" == *"%K%"* ]]; then
        echo "${template//%K%/$k_value}"
        return
    fi
    local dir
    dir=$(dirname "$template")
    local base
    base=$(basename "$template")
    if [[ "$base" == *.bin ]]; then
        local prefix="${base%.bin}"
        if [[ "$prefix" =~ _k[0-9]+$ ]]; then
            echo "$template"
        else
            echo "${dir}/${prefix}_k${k_value}.bin"
        fi
    else
        if [[ "$template" =~ _k[0-9]+$ ]]; then
            echo "$template"
        else
            echo "${template}_k${k_value}"
        fi
    fi
}

update_params_file_for_k() {
    local new_path
    new_path=$(derive_params_path_for_k "$K")
    if [ -n "$new_path" ]; then
        PARAMS_FILE="$new_path"
        export PARAMS_FILE
    fi
}

update_params_file_for_k

if [[ -z "${PROOF_SYSTEM:-}" ]]; then
    if [[ "$(echo "$INFERENCE_USE_NOVA" | tr '[:upper:]' '[:lower:]')" =~ ^(1|true|yes)$ ]]; then
        export PROOF_SYSTEM="nova-halo2"
    elif [[ "$(echo "$INFERENCE_USE_RECURSIVE" | tr '[:upper:]' '[:lower:]')" =~ ^(1|true|yes)$ ]]; then
        export PROOF_SYSTEM="halo2-recursive"
    fi
fi

# Transcript 选择：证明的编码/验证 transcript 由 PROXYZK_PROOF_TRANSCRIPT 控制。
# 若用户未显式设置，则按 PROOF_SYSTEM 名称做最小映射，避免“用错 transcript 还以为是电路错”。
if [[ -z "${PROXYZK_PROOF_TRANSCRIPT:-}" ]] && [[ -n "${PROOF_SYSTEM:-}" ]]; then
    __proof_system_lc="$(echo "${PROOF_SYSTEM}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$__proof_system_lc" == *"kzg-in-circuit"* ]] || [[ "$__proof_system_lc" == *"poseidon"* ]]; then
        export PROXYZK_PROOF_TRANSCRIPT="poseidon"
    elif [[ "$__proof_system_lc" == *"keccak"* ]]; then
        export PROXYZK_PROOF_TRANSCRIPT="keccak"
    fi
    unset __proof_system_lc
fi

# 本地构建缓存目录放在项目内，避免跨磁盘 rename 问题
: "${LOCAL_BUILD_ROOT:=${PROJECT_ROOT}/.local_build}"
LOCAL_TARGET_DIR="${LOCAL_BUILD_ROOT}/target"
LOCAL_TMP_DIR="${LOCAL_BUILD_ROOT}/tmp"
PARAMS_META_K=""
DP_TESTS_RAN=false
TRAINING_JOBS=()
USE_TRAINING_DISCOVERY=false
PROJECT_COMPILED=false
WITNESS_REPAIR_RAN=false
STAGE_AGGREGATION_HINT_EMITTED=false

infer_scales_from_inference_witness() {
    local witness_path="$1"
    python3 - "$witness_path" <<'PY'
import json, sys
p = sys.argv[1]
try:
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
except Exception:
    print("")
    raise SystemExit(0)

def pick_int(d, key):
    v = d.get(key)
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        try:
            return int(v.strip())
        except Exception:
            return None
    return None

q = pick_int(data, "quant_scale")
w = pick_int(data, "weight_scale")
if isinstance(data.get("meta"), dict):
    q = q if q is not None else pick_int(data["meta"], "quant_scale")
    w = w if w is not None else pick_int(data["meta"], "weight_scale")

out = []
if q is not None:
    out.append(f"quant_scale={q}")
if w is not None:
    out.append(f"weight_scale={w}")
print(" ".join(out))
PY
}

infer_scales_from_inference_dir() {
    local dir="$1"
    local -a candidates=()
    candidates+=(
        "${dir}/inference_client${CLIENT_START}_round${ROUND_START}.json"
        "${dir}/inference_client0_round0.json"
    )
    local found=""
    local cand
    for cand in "${candidates[@]}"; do
        if [ -f "$cand" ]; then
            found="$cand"
            break
        fi
    done
    if [ -z "$found" ]; then
        found="$(find "$dir" -maxdepth 1 -type f -name "inference_client*_round*.json" 2>/dev/null | sort | head -n 1 || true)"
    fi
    if [ -z "$found" ]; then
        echo ""
        return 0
    fi
    infer_scales_from_inference_witness "$found"
}

maybe_setup_icicle_frontend_env() {
    local features_lc backend_lc ntt_lc want
    features_lc="$(echo "${FEATURES:-}" | tr '[:upper:]' '[:lower:]')"
    backend_lc="$(echo "${PROXYZK_GPU_BACKEND:-}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    ntt_lc="$(echo "${PROXYZK_ICICLE_NTT:-0}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"

    want=0
    if [[ "$features_lc" == *"gpu_icicle"* ]] || [[ "$backend_lc" == "icicle" ]] || [[ "$ntt_lc" =~ ^(1|true|yes|on)$ ]]; then
        want=1
    fi
    if [[ "$want" -ne 1 ]]; then
        return 0
    fi

    local lib_dir="${PROXYZK_ICICLE_FRONTEND_INSTALL_DIR:-${ICICLE_FRONTEND_INSTALL_DIR:-}}"
    if [[ -z "${lib_dir}" ]]; then
        lib_dir="$(ls -td "${HOME}/.cache/proxyzk/icicle"/*/icicle/lib 2>/dev/null | head -n 1 || true)"
    fi

    if [[ -z "${lib_dir}" ]] || [[ ! -d "${lib_dir}" ]]; then
        log_warn "检测到启用 ICICLE，但未找到 frontend lib 目录。请先运行: bash model/scripts/install_icicle_frontend.sh"
        return 0
    fi

    export ICICLE_FRONTEND_INSTALL_DIR="${ICICLE_FRONTEND_INSTALL_DIR:-$lib_dir}"
    export PROXYZK_ICICLE_FRONTEND_INSTALL_DIR="${PROXYZK_ICICLE_FRONTEND_INSTALL_DIR:-$lib_dir}"
    # Icicle backend (CUDA/ROCm/CPU plugin) is loaded by libicicle_device at runtime.
    # If not explicitly set, point it at the conventional "<frontend>/backend" folder.
    if [ -z "${ICICLE_BACKEND_INSTALL_DIR:-}" ] && [ -d "${lib_dir}/backend" ]; then
        export ICICLE_BACKEND_INSTALL_DIR="${lib_dir}/backend"
    fi

    # 运行时动态链接需要 libicicle_*.so 可被 loader 找到；优先通过 LD_LIBRARY_PATH 注入。
    if [[ ":${LD_LIBRARY_PATH:-}:" != *":${lib_dir}:"* ]]; then
        export LD_LIBRARY_PATH="${lib_dir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
    if [ -n "${ICICLE_BACKEND_INSTALL_DIR:-}" ] && [ -d "${ICICLE_BACKEND_INSTALL_DIR}" ]; then
        if [[ ":${LD_LIBRARY_PATH:-}:" != *":${ICICLE_BACKEND_INSTALL_DIR}:"* ]]; then
            export LD_LIBRARY_PATH="${ICICLE_BACKEND_INSTALL_DIR}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        # The CUDA backend plugins live under backend/cuda and backend/<field|curve>/cuda (and sometimes deeper).
        # Add all existing "*cuda" folders so dlopen can resolve transitive deps reliably.
        local old_nullglob
        old_nullglob="$(shopt -p nullglob || true)"
        shopt -s nullglob
        local subdir
        for subdir in \
            "${ICICLE_BACKEND_INSTALL_DIR}/cuda" \
            "${ICICLE_BACKEND_INSTALL_DIR}"/*/cuda \
            "${ICICLE_BACKEND_INSTALL_DIR}"/*/*/cuda; do
            if [ -d "${subdir}" ] && [[ ":${LD_LIBRARY_PATH:-}:" != *":${subdir}:"* ]]; then
                export LD_LIBRARY_PATH="${subdir}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
            fi
        done
        eval "${old_nullglob}" >/dev/null 2>&1 || true
    fi

    log_debug "ICICLE frontend libs: ${lib_dir}"
}

auto_resolve_binary() {
    local original="${BIN:-}"
    local candidates=()
    if [ -n "$original" ]; then
        candidates+=("$original")
    fi
    candidates+=(
        "${PROJECT_ROOT}/target/release/proxyzk"
        "${PROJECT_ROOT}/target_local/release/proxyzk"
    )
    if [ -n "${CARGO_TARGET_DIR:-}" ]; then
        candidates+=("${CARGO_TARGET_DIR}/release/proxyzk")
    fi
    candidates+=("${LOCAL_TARGET_DIR}/release/proxyzk")

    for cand in "${candidates[@]}"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then
            if [ -n "$original" ] && [ "$cand" != "$original" ]; then
                log_warn "指定的 BIN=${original} 不存在，自动切换到 ${cand}"
            fi
            BIN="$cand"
            export BIN
            log_debug "自动检测 ProxyZK 二进制: $BIN"
            return 0
        fi
    done
    return 1
}

should_prefer_proxy_proof() {
    local flag="$(echo "${PREFER_PROXY_PROOF:-true}" | tr '[:upper:]' '[:lower:]')"
    local proof_type_lower="$(echo "${PROOF_TYPE:-}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$proof_type_lower" != "inference" ]]; then
        return 1
    fi
    if [[ "$flag" == "false" || "$flag" == "0" || "$flag" == "no" ]]; then
        return 1
    fi
    return 0
}

maybe_switch_to_proxy_dir() {
    local trigger_dir="$1"
    shift
    local proxies=("$@")
    for proxy in "${proxies[@]}"; do
        if [ -d "$proxy" ]; then
            if [ "$trigger_dir" != "$proxy" ] && [ -n "$trigger_dir" ]; then
                log_warn "检测到 inference 证明，自动切换到 Proxy witness 目录: $proxy"
            fi
            PROOF_DIR="$proxy"
            export PROOF_DIR
            log_debug "证明输入目录：$PROOF_DIR"
            return 0
        fi
    done
    return 1
}

ensure_proof_dir() {
    local original="${PROOF_DIR:-}"
    local proxy_candidates=()
    if should_prefer_proxy_proof; then
        proxy_candidates=(
            "${PROJECT_ROOT}/proof_proxyzk"
            "${PROJECT_ROOT}/model/proof_proxyzk"
            "$(dirname "$PROJECT_ROOT")/proof_proxyzk"
        )
    fi

    if [ -n "$original" ] && [ -d "$original" ]; then
        if should_prefer_proxy_proof && [[ "$original" == "${PROJECT_ROOT}/proof" || "$original" == "${PROJECT_ROOT}/model/proof" ]]; then
            if maybe_switch_to_proxy_dir "$original" "${proxy_candidates[@]}"; then
                return 0
            fi
        fi
        PROOF_DIR="$original"
        export PROOF_DIR
        log_debug "证明输入目录：$PROOF_DIR"
        return 0
    fi

    local candidates=()
    if [ -n "$original" ]; then
        candidates+=("$original")
    fi
    if [ ${#proxy_candidates[@]} -gt 0 ]; then
        candidates+=("${proxy_candidates[@]}")
    fi
    candidates+=(
        "${PROJECT_ROOT}/proof"
        "${PROJECT_ROOT}/model/proof"
        "$(dirname "$PROJECT_ROOT")/proof"
    )
    for cand in "${candidates[@]}"; do
        if [ -n "$cand" ] && [ -d "$cand" ]; then
            if should_prefer_proxy_proof && [[ "$cand" != "$original" ]]; then
                if maybe_switch_to_proxy_dir "$cand" "${proxy_candidates[@]}"; then
                    return 0
                fi
            fi
            if [ -n "$original" ] && [ "$cand" != "$original" ]; then
                log_warn "指定的 PROOF_DIR=${original} 不存在，自动切换到 ${cand}"
            fi
            PROOF_DIR="$cand"
            export PROOF_DIR
            log_debug "证明输入目录：$PROOF_DIR"
            return 0
        fi
    done
    log_error "未找到有效的证明输入目录，请设置 PROOF_DIR 指向包含 round_* 文件的路径"
    exit 1
}

# 优先将 Cargo 构建目录固定在项目所在磁盘，避免跨设备 rename/link
if [ -z "${CARGO_TARGET_DIR:-}" ]; then
    export CARGO_TARGET_DIR="$LOCAL_TARGET_DIR"
else
    echo "[ProxyZK][$(date +%T)] ⚠️  WARNING: 使用外部提供的 CARGO_TARGET_DIR=${CARGO_TARGET_DIR}，请确认与项目同盘" >&2
fi
if [ -z "${CARGO_TARGET_TMPDIR:-}" ]; then
    export CARGO_TARGET_TMPDIR="$LOCAL_TMP_DIR"
fi


# 初始化日志目录
if [ "$ENABLE_LOG" = "true" ]; then
    mkdir -p "$LOG_DIR"

    # 清理旧日志（保留最近的 MAX_LOG_FILES 个）
    log_count=$(find "$LOG_DIR" -name "zk_run_*.log" 2>/dev/null | wc -l)
    if [ "$log_count" -gt "$MAX_LOG_FILES" ]; then
        find "$LOG_DIR" -name "zk_run_*.log" | sort | head -n -"$MAX_LOG_FILES" | xargs rm -f
    fi

    # 写入日志头
    {
        echo "========================================="
        echo "ProxyZK 运行日志（支持递归聚合）"
        echo "========================================="
        echo "开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
        echo "脚本路径: $0"
        echo "工作目录: $(pwd)"
        echo "日志文件: $LOG_FILE"
        echo "========================================="
        echo ""
    } >> "$LOG_FILE"
fi

# 时间统计变量
SCRIPT_START_TIME_MS=$(date +%s%3N)
declare -A OPERATION_TIMES
declare -A PROOF_TIMES
LAST_INFERENCE_ELAPSED_MS=0
LAST_INFERENCE_NEEDS_RESPLIT=false
STAGE_AGGREGATION_HINT_EMITTED=false
declare -A PROOF_SIZES
declare -A PROOF_SIZE_SUM_BYTES
declare -A PROOF_SIZE_COUNT
declare -A AVAILABLE_SUBCOMMANDS
SUBCOMMANDS_DETECTED=false
FULL_RECURSIVE_FEATURE_PROBED=false
FULL_RECURSIVE_FEATURE_AVAILABLE=false

# 日志函数 - 同时输出到终端和文件
log() {
    local level="${LOG_LEVEL:-INFO}"
    local timestamp="$(date +%T)"
    local message="[ProxyZK][$timestamp] $*"

    # 输出到终端
    echo "$message"

    # 输出到日志文件
    if [ "$ENABLE_LOG" = "true" ]; then
        echo "[${level}][$timestamp] $*" >> "$LOG_FILE"
    fi
}

# 错误日志
log_error() {
    local timestamp="$(date +%T)"
    local message="[ProxyZK][$timestamp] ❌ ERROR: $*"

    # 输出到终端（stderr）
    echo "$message" >&2

    # 输出到日志文件
    if [ "$ENABLE_LOG" = "true" ]; then
        echo "[ERROR][$timestamp] $*" >> "$LOG_FILE"
    fi
}

# 警告日志
log_warn() {
    local timestamp="$(date +%T)"
    local message="[ProxyZK][$timestamp] ⚠️  WARNING: $*"

    # 输出到终端
    echo "$message"

    # 输出到日志文件
    if [ "$ENABLE_LOG" = "true" ]; then
        echo "[WARNING][$timestamp] $*" >> "$LOG_FILE"
    fi
}

# 调试日志
log_debug() {
    if [ "$LOG_LEVEL" = "DEBUG" ]; then
        local timestamp="$(date +%T)"
        local message="[ProxyZK][$timestamp] 🔍 DEBUG: $*"

        # 输出到终端
        echo "$message"

        # 输出到日志文件
        if [ "$ENABLE_LOG" = "true" ]; then
            echo "[DEBUG][$timestamp] $*" >> "$LOG_FILE"
        fi
    fi
}

should_patch_aggregate() {
    local flag="${AGGREGATE_PATCH_OUTPUTS:-1}"
    flag="$(echo "$flag" | tr '[:upper:]' '[:lower:]')"
    if [[ $flag =~ $PATCH_BOOL_RE ]]; then
        return 0
    fi
    return 1
}

is_truthy() {
    local flag="${1:-}"
    flag="$(echo "$flag" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    [[ "$flag" =~ ^(1|true|yes|on|enable|enabled)$ ]]
}

normalize_aggregation_full_recursive_mode() {
    local mode="${AGGREGATION_FULL_RECURSIVE:-auto}"
    # 兼容别名：当显式设置 AGGREGATION_FORCE_FULL_RECURSIVE=true 时，提升为强制 full。
    if [ -n "${AGGREGATION_FORCE_FULL_RECURSIVE:-}" ] && is_truthy "${AGGREGATION_FORCE_FULL_RECURSIVE:-}"; then
        mode="true"
    fi
    mode="$(echo "$mode" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
    case "$mode" in
        1|true|yes|on|force|full)
            echo "full"
            ;;
        0|false|no|off|hash|legacy)
            echo "hash"
            ;;
        auto|"")
            echo "auto"
            ;;
        *)
            log_warn "未知 AGGREGATION_FULL_RECURSIVE=${AGGREGATION_FULL_RECURSIVE}，按 auto 处理"
            echo "auto"
            ;;
    esac
}

probe_full_recursive_feature_support() {
    if [ "$FULL_RECURSIVE_FEATURE_PROBED" = "true" ]; then
        if [ "$FULL_RECURSIVE_FEATURE_AVAILABLE" = "true" ]; then
            return 0
        fi
        return 1
    fi

    FULL_RECURSIVE_FEATURE_PROBED=true
    FULL_RECURSIVE_FEATURE_AVAILABLE=false

    local probe_output=""
    set +e
    probe_output=$("$BIN" aggregate --full-recursive \
        --params "/tmp/proxyzk_recursive_probe_params.bin" \
        --proof "/tmp/proxyzk_recursive_probe_a.proof" \
        --proof "/tmp/proxyzk_recursive_probe_b.proof" \
        --output "/tmp/proxyzk_recursive_probe_out.json" 2>&1)
    local probe_status=$?
    set -e

    if echo "$probe_output" | grep -q "需要编译 feature \`recursive_snark\`"; then
        FULL_RECURSIVE_FEATURE_AVAILABLE=false
        log_debug "full-recursive feature probe: unavailable (status=$probe_status)"
        return 1
    fi

    FULL_RECURSIVE_FEATURE_AVAILABLE=true
    log_debug "full-recursive feature probe: available (status=$probe_status)"
    return 0
}

check_full_recursive_leaf_requirements() {
    if [ "$#" -lt 2 ]; then
        log_warn "[full-recursive] proof 数量少于 2，不满足递归聚合要求"
        return 1
    fi

    local inspect_output=""
    set +e
    inspect_output=$(python3 - "$@" <<'PY'
import json
import os
import sys
from pathlib import Path

proofs = sys.argv[1:]
errors = []
for p in proofs:
    proof_path = Path(p)
    name = proof_path.name
    try:
        with open(proof_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception as e:
        errors.append(f"{name}: 解析 proof JSON 失败: {e}")
        continue

    transcript = str(raw.get("transcript") or "").strip().lower()
    if transcript != "poseidon":
        errors.append(f"{name}: transcript={transcript or '<missing>'}（需要 poseidon）")

    source = raw.get("source") if isinstance(raw.get("source"), dict) else {}
    params_raw = source.get("params")
    if not isinstance(params_raw, str) or not params_raw.strip():
        errors.append(f"{name}: 缺少 source.params")
        continue

    params_path = Path(params_raw.strip())
    if not params_path.is_absolute():
        params_path = proof_path.parent / params_path
    if not params_path.exists():
        errors.append(f"{name}: source.params 不存在 -> {params_path}")

if errors:
    print(f"共 {len(errors)} 个前提问题（最多展示 8 条）:")
    for item in errors[:8]:
        print(item)
    sys.exit(1)
sys.exit(0)
PY
)
    local inspect_status=$?
    set -e

    if [ $inspect_status -eq 0 ]; then
        return 0
    fi

    while IFS= read -r line; do
        [ -n "$line" ] && log_warn "[full-recursive] $line"
    done <<< "$inspect_output"
    return 1
}

select_aggregation_mode() {
    local requested_mode
    requested_mode="$(normalize_aggregation_full_recursive_mode)"
    case "$requested_mode" in
        hash)
            echo "hash"
            return 0
            ;;
        full)
            if ! probe_full_recursive_feature_support; then
                log_error "AGGREGATION_FULL_RECURSIVE=full，但当前二进制未启用 recursive_snark feature。请用 FEATURES=recursive_snark 重新编译。"
                return 1
            fi
            if ! check_full_recursive_leaf_requirements "$@"; then
                log_error "AGGREGATION_FULL_RECURSIVE=full，但 leaf proofs 不满足 full-recursive 前提（poseidon transcript + source.params）。"
                return 1
            fi
            echo "full"
            return 0
            ;;
        auto)
            if ! probe_full_recursive_feature_support; then
                log "ℹ️  当前二进制未启用 recursive_snark feature，聚合回退到 hash-tree（如需 full-recursive，请设置 FEATURES=recursive_snark 后 ACTION=compile）。"
                echo "hash"
                return 0
            fi
            if check_full_recursive_leaf_requirements "$@"; then
                echo "full"
            else
                log "ℹ️  leaf proofs 不满足 full-recursive 前提，聚合回退到 hash-tree。"
                echo "hash"
            fi
            return 0
            ;;
    esac
}

aggregate_patch_outputs_inline() {
    local patch_index_path="$1"
    local base_dir="$2"
    local proof_root="$3"
    local agg_script="$REPO_ROOT/scripts/aggregate_patch_outputs.py"
    if [ ! -f "$agg_script" ]; then
        log_warn "aggregate_patch_outputs.py 缺失，跳过聚合"
        return
    fi
    local agg_base_dir="${AGGREGATE_BASE_DIR:-$base_dir}"
    local agg_output="${AGGREGATE_OUTPUT_PATH:-$proof_root/patch_aggregate.json}"
    mkdir -p "$(dirname "$agg_output")"
    log "[patch] 聚合 patch 输出 (base_dir=$agg_base_dir)"
    if ! python3 "$agg_script" "$patch_index_path" --base-dir "$agg_base_dir" --output "$agg_output"; then
        log_warn "patch 输出聚合失败: $agg_output"
        return
    fi
    log "[patch] 聚合 Poseidon 已写入: $agg_output"
}

run_patch_index_mode() {
    local patch_index_input="$1"
    shift
    local extra_args=("$@")
    local patch_index_path
    patch_index_path="$(cd "$(dirname "$patch_index_input")" && pwd)/$(basename "$patch_index_input")"
    if [ ! -f "$patch_index_path" ]; then
        log_error "PATCH_INDEX_FILE 不存在: $patch_index_path"
        exit 1
    fi

    log "🔁 进入 patch 证明模式: $patch_index_path"

    local patch_rows=()
    if ! mapfile -t patch_rows < <(python3 - "$patch_index_path" <<'PY'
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
    ); then
        log_error "解析 patch 索引失败: $patch_index_path"
        exit 1
    fi

    if [ ${#patch_rows[@]} -lt 1 ]; then
        log_error "patch 索引文件格式错误: $patch_index_path"
        exit 1
    fi

    local client round
    IFS='|' read -r client round <<<"${patch_rows[0]}"
    if ! [[ "$client" =~ ^[0-9]+$ && "$round" =~ ^[0-9]+$ ]]; then
        log_error "patch 索引缺少 client/round 元数据"
        exit 1
    fi
    local patch_entries=("${patch_rows[@]:1}")
    if [ ${#patch_entries[@]} -eq 0 ]; then
        log_error "patch 索引中没有任何条目"
        exit 1
    fi

    local base_dir="$(cd "$(dirname "$patch_index_path")" && pwd)"
    local work_root="${base_dir}/patch_work"
    local proof_root="${base_dir}/patch_proofs"
    mkdir -p "$work_root" "$proof_root"

    local idx
    for idx in "${!patch_entries[@]}"; do
        local entry="${patch_entries[$idx]}"
        local p_index p_row p_col p_onnx p_witness p_region
        IFS='|' read -r p_index p_row p_col p_onnx p_witness p_region <<<"$entry"
        local tag=$(printf "patch%03d_r%03d_c%03d" "$p_index" "$p_row" "$p_col")
        local work_dir="$work_root/$tag"
        local out_dir="$proof_root/$tag"
        rm -rf "$work_dir" "$out_dir"
        mkdir -p "$work_dir" "$out_dir"

        local copy_patterns=(
            "round_${round}_client_${client}_*.json"
            "round_${round}_client_${client}_*.bin"
            "input_client${client}_round${round}.json"
            "calibration_client${client}_round${round}.json"
            "teacher_logits_client${client}_round${round}.json"
            "dp_noise_client${client}_round${round}.json"
            "noisy_logits_client${client}_round${round}.json"
            "gradients_client${client}_round${round}.json"
            "weights_old_client${client}_round${round}.json"
            "weights_new_client${client}_round${round}.json"
            "training_witness_client${client}_round${round}.json"
            "quant_meta_client${client}_round${round}.json"
        )
        shopt -s nullglob
        local pattern
        for pattern in "${copy_patterns[@]}"; do
            local src
            for src in "$base_dir"/$pattern; do
                [ -e "$src" ] || continue
                cp "$src" "$work_dir/"
            done
        done
        shopt -u nullglob

        if [ ! -f "$base_dir/$p_onnx" ] || [ ! -f "$base_dir/$p_witness" ]; then
            log_error "缺少 patch 资产 ($tag): $p_onnx / $p_witness"
            exit 1
        fi

        cp "$base_dir/$p_onnx" "$work_dir/model_client${client}_round${round}.onnx"
        cp "$base_dir/$p_witness" "$work_dir/inference_client${client}_round${round}.json"
        local stage_spec_src="$base_dir/${p_witness%.json}_stage_spec.json"
        if [ -f "$stage_spec_src" ]; then
            local stage_spec_dst="$work_dir/inference_client${client}_round${round}_stage_spec.json"
            cp "$stage_spec_src" "$stage_spec_dst"
        fi

        log "[patch] 运行 patch ${tag} (client=${client}, round=${round})"
        (
            cd "$REPO_ROOT"
            PATCH_INDEX_FILE= PATCH_INDEX= \
            PROOF_DIR="$work_dir" OUTPUT_DIR="$out_dir" \
            bash "$SCRIPT_DIR/zk_run.sh" ACTION="${ACTION:-prove}" PROOF_TYPE="${PROOF_TYPE:-inference}" "${extra_args[@]}"
        )
        local status=$?
        if [ $status -ne 0 ]; then
            log_error "patch ${tag} 证明失败 (status=$status)"
            exit $status
        fi

        if [ -n "$p_region" ]; then
            echo "$p_region" > "$out_dir/region.txt"
        fi
        cp "$work_dir/inference_client${client}_round${round}.json" "$out_dir/"
        cp "$work_dir/model_client${client}_round${round}.onnx" "$out_dir/"
        log "[patch] 产物已保存至 $out_dir"
    done

    log "[patch] 全部 patch 已处理，目录: $proof_root"

    if should_patch_aggregate; then
        aggregate_patch_outputs_inline "$patch_index_path" "$base_dir" "$proof_root"
    fi

    log "[patch] patch 模式执行完毕"
    exit 0
}

if [ -n "$PATCH_INDEX_FILE" ]; then
    run_patch_index_mode "$PATCH_INDEX_FILE" "$@"
fi

# 确认证明目录存在（若用户未显式设置则自动探测）
ensure_proof_dir

maybe_warn_proof_dir() {
    local proof_type_lower
    proof_type_lower="$(echo "${PROOF_TYPE:-}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$proof_type_lower" != "inference" && "$proof_type_lower" != "all" ]]; then
        return
    fi
    if [ -z "${PROOF_DIR:-}" ]; then
        log_warn "推理证明未检测到 PROOF_DIR，可能导致使用旧 witness"
        return
    fi
    local preferred="${PROJECT_ROOT}/proof_proxyzk"
    log "Inference 证明输入目录：${PROOF_DIR}"
    if [[ "$PROOF_DIR" != "$preferred" ]]; then
        log_warn "当前 PROOF_DIR=${PROOF_DIR}，若需使用 ProxyZK witness 请设置 PROOF_DIR=${preferred}"
    fi
}

maybe_warn_proof_dir

strip_tile_metadata() {
    local witness_path="$1"
    if [ ! -f "$witness_path" ]; then
        return 0
    fi
    local flag
    flag=$(echo "${INFERENCE_STRIP_TILES:-true}" | tr '[:upper:]' '[:lower:]')
    if [[ ! "$flag" =~ ^(1|true|yes|on)$ ]]; then
        return 0
    fi
    python3 - "$witness_path" <<'PY' || return 1
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
data = json.load(p.open("r", encoding="utf-8"))
layers = data.get("layers") or data.get("layer_states") or []
changed = False
for layer in layers:
    if not isinstance(layer, dict):
        continue
    if layer.pop("tile_outputs", None) is not None:
        changed = True
    attrs = layer.get("attrs")
    if isinstance(attrs, dict) and attrs.pop("tile_plan", None) is not None:
        changed = True
if changed:
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
PY
}

filter_proxyzk_output() {
    local flag="$(echo "${FILTER_CONSTRAINT_LOGS:-true}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$flag" == "false" || "$flag" == "0" || "$flag" == "no" ]]; then
        command cat
        return
    fi

    python3 -u -c '
import sys
DROP_MARKERS = ("📝 验证电路", "🔍 验证电路")
NOTICE = "（细节已折叠，设置 FILTER_CONSTRAINT_LOGS=false 可查看原始输出）"
for raw_bytes in sys.stdin.buffer:
    raw = raw_bytes.decode("utf-8", errors="ignore")
    if any(marker in raw for marker in DROP_MARKERS):
        continue
    if "ConstraintNotSatisfied" in raw:
        prefix, _, _ = raw.partition("ConstraintNotSatisfied")
        prefix = prefix.rstrip()
        count = raw.count("ConstraintNotSatisfied")
        if prefix:
            summary = f"{prefix}ConstraintNotSatisfied ×{count}{NOTICE}"
        else:
            summary = f"ConstraintNotSatisfied ×{count}{NOTICE}"
        print(summary, flush=True)
        continue
    sys.stdout.write(raw)
    sys.stdout.flush()
'
}

maybe_repair_inference_witness_dir() {
    # 若用户要求保留自定义 StageSpec，则跳过自动修补（避免重写 StageSpec）
    if [[ "${KEEP_STAGE_SPEC:-${INFERENCE_KEEP_STAGE_SPEC:-${PROXYZK_KEEP_STAGE_SPEC:-0}}}" =~ ^(1|true|yes)$ ]]; then
        log_debug "KEEP_STAGE_SPEC=1，跳过 witness 自动修补以避免覆盖自定义 StageSpec"
        return 0
    fi
    local flag="$(echo "${AUTO_REPAIR_INFERENCE_WITNESS:-true}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$flag" == "false" || "$flag" == "0" || "$flag" == "no" ]]; then
        log_debug "AUTO_REPAIR_INFERENCE_WITNESS=${AUTO_REPAIR_INFERENCE_WITNESS}，跳过 witness 修补"
        return 0
    fi

    if [ "$WITNESS_REPAIR_RAN" = "true" ]; then
        log_debug "已执行过 witness 修补，跳过重复调用"
        return 0
    fi

    local proof_type_lower="$(echo "${PROOF_TYPE:-}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$proof_type_lower" != "inference" && "$proof_type_lower" != "all" ]]; then
        log_debug "PROOF_TYPE=${PROOF_TYPE} 未包含推理证明，自动修补步骤跳过"
        return 0
    fi

    local witness_dir="${PROOF_DIR:-}"
    if [ -z "$witness_dir" ] || [ ! -d "$witness_dir" ]; then
        log_warn "自动修补 witness 失败：PROOF_DIR=${witness_dir:-<未设置>} 不存在"
        return 0
    fi

    local repair_script=""
    local parent_root
    parent_root="$(cd "$PROJECT_ROOT/.." && pwd)"
    local script_candidates=(
        "$PROJECT_ROOT/scripts/repair_inference_artifacts.py"
        "$parent_root/scripts/repair_inference_artifacts.py"
    )
    local candidate
    for candidate in "${script_candidates[@]}"; do
        if [ -f "$candidate" ]; then
            repair_script="$candidate"
            break
        fi
    done

    if [ -z "$repair_script" ]; then
        log_warn "未找到 repair_inference_artifacts.py，跳过自动修补"
        return 0
    fi

    local quant_scale="${PROXYZK_QUANT_SCALE:-}"
    if [ "$PROXYZK_QUANT_SCALE_USER_SET" = "false" ] || [ -z "$quant_scale" ]; then
        local inferred
        inferred="$(infer_scales_from_inference_dir "$witness_dir" || true)"
        if [[ "$inferred" == *"quant_scale="* ]]; then
            quant_scale="$(echo "$inferred" | sed -n 's/.*quant_scale=\([0-9][0-9]*\).*/\1/p')"
        fi
    fi
    if [ -z "$quant_scale" ]; then
        quant_scale=256
    fi
    log "使用 witness 目录: ${PROOF_DIR:-$witness_dir}"
    log "🧹 自动修补 inference witness (dir=$witness_dir, quant_scale=$quant_scale)"
    set +e
    python3 -u "$repair_script" \
        --dir "$witness_dir" \
        --quant-scale "$quant_scale" \
        --update-relu 2>&1 | tee -a "$LOG_FILE"
    local repair_status=${PIPESTATUS[0]}
    set -e

    if [ $repair_status -ne 0 ]; then
        log_warn "witness 修补脚本返回非零状态($repair_status)，请手动确认：python3 $repair_script --dir $witness_dir --quant-scale $quant_scale --update-relu"
        return 0
    fi

    WITNESS_REPAIR_RAN=true
    log "✅ inference witness 修补完成: $witness_dir"
}

# 探测 ProxyZK 支持的子命令（只执行一次并缓存）
detect_proxyzk_subcommands() {
    if [ "$SUBCOMMANDS_DETECTED" = "true" ]; then
        return 0
    fi

    if ! check_binary >/dev/null; then
        return 1
    fi

    local help_output
    if ! help_output=$("$BIN" --help 2>/dev/null); then
        log_warn "无法读取 ProxyZK --help 输出，跳过子命令探测"
        return 1
    fi

    for subcmd in setup train aggregate dp demo mutual inference "verify-sig"; do
        if echo "$help_output" | grep -Eq "^[[:space:]]+$subcmd([[:space:]]|$)"; then
            AVAILABLE_SUBCOMMANDS[$subcmd]=1
        else
            AVAILABLE_SUBCOMMANDS[$subcmd]=0
        fi
    done

    SUBCOMMANDS_DETECTED=true
}

is_subcommand_available() {
    local name="$1"
    detect_proxyzk_subcommands || return 1
    if [ "${AVAILABLE_SUBCOMMANDS[$name]}" = "1" ]; then
        return 0
    fi
    return 1
}

update_proof_stats() {
    local status=$1
    if [ $status -eq 0 ]; then
        success_proofs=$((success_proofs + 1))
    elif [ $status -eq 2 ]; then
        skipped_proofs=$((skipped_proofs + 1))
    fi
    total_proofs=$((total_proofs + 1))
}

run_proof_with_stats() {
    if "$@"; then
        update_proof_stats 0
        return 0
    else
        local status=$?
        update_proof_stats $status
        return $status
    fi
}

discover_training_inputs() {
    TRAINING_JOBS=()
    USE_TRAINING_DISCOVERY=false
    if [ ! -d "$PROOF_DIR" ]; then
        return 1
    fi
    mapfile -t local_files < <(find "$PROOF_DIR" -maxdepth 1 -type f -name "round_*_client_*_weights_old.json" 2>/dev/null | sort)
    if [ ${#local_files[@]} -eq 0 ]; then
        return 1
    fi
    declare -A seen_pairs=()
    for file_path in "${local_files[@]}"; do
        local base
        base="$(basename "$file_path")"
        if [[ $base =~ ^round_([0-9]+)_client_([0-9]+)_weights_old\.json$ ]]; then
            local round="${BASH_REMATCH[1]}"
            local client="${BASH_REMATCH[2]}"
            local key="${client}:${round}"
            if [ -z "${seen_pairs[$key]}" ]; then
                TRAINING_JOBS+=("$key")
                seen_pairs[$key]=1
            fi
        fi
    done
    if [ ${#TRAINING_JOBS[@]} -eq 0 ]; then
        return 1
    fi
    USE_TRAINING_DISCOVERY=true
    return 0
}

auto_adjust_training_k() {
    if [ ! -d "$PROOF_DIR" ]; then
        return
    fi
    local result
result=$(
    python3 - "$PROOF_DIR" <<'PY' 2>/dev/null
import json, sys, math
from pathlib import Path
root = Path(sys.argv[1])
max_len = 0
for path in root.glob("round_*_client_*_weights_old.json"):
    try:
        data = json.loads(path.read_text())
        weights = data.get("weights")
        if isinstance(weights, list):
            max_len = max(max_len, len(weights))
    except Exception:
        continue
if max_len:
    required = max(17, (max_len - 1).bit_length())
    print(f"{max_len} {required}")
else:
    print("0 0")
PY
    )
    local status=$?
    if [ $status -ne 0 ] || [ -z "$result" ]; then
        return
    fi
    local max_len required_k
    read -r max_len required_k <<< "$result"
    if [ -z "$required_k" ] || [ "$required_k" -le 0 ]; then
        return
    fi
    if [ "$required_k" -gt "$K" ]; then
        log "⚙️  自动检测最大权重长度为 $max_len，需要 k=$required_k (原 K=$K)"
        K="$required_k"
    fi
}

run_training_jobs_from_list() {
    local job
    for job in "${TRAINING_JOBS[@]}"; do
        IFS=':' read -r client round <<< "$job"
        log ""
        log "--- Client $client, Round $round (auto-detected) ---"
        run_proof_with_stats generate_training_proof "$client" "$round"
    done
}

# 时间&统计工具函数
current_millis() {
    date +%s%3N
}

format_duration_ms() {
    local ms=$1
    if [ -z "$ms" ]; then
        echo "-"
        return
    fi
    if [ "$ms" -lt 1000 ]; then
        printf "%d ms" "$ms"
        return
    fi
    local seconds
    seconds=$(awk -v total="$ms" 'BEGIN { printf "%.3f", total/1000 }')
    printf "%d ms (%s 秒)" "$ms" "$seconds"
}

format_bytes() {
    local bytes=$1
    if [ -z "$bytes" ] || [ "$bytes" -le 0 ]; then
        echo "0 B"
        return
    fi
    awk -v b="$bytes" 'BEGIN {
        n = split("B KB MB GB TB PB", units, " ");
        val = b + 0.0;
        idx = 1;
        while (val >= 1024 && idx < n) {
            val = val / 1024.0;
            idx++;
        }
        printf "%.2f%s (%d B)", val, units[idx], b;
    }'
}

get_file_size_bytes() {
    local file="$1"
    if [ ! -f "$file" ]; then
        return 1
    fi

    local size
    if size=$(stat -c%s "$file" 2>/dev/null); then
        echo "$size"
        return 0
    elif size=$(stat -f%z "$file" 2>/dev/null); then
        echo "$size"
        return 0
    fi

    size=$(python3 - "$file" <<'PY' 2>/dev/null
import os, sys
path = sys.argv[1]
try:
    print(os.path.getsize(path))
except OSError:
    sys.exit(1)
PY
    ) || return 1

    echo "$size"
}

record_proof_size() {
    local proof_type="$1"
    local proof_id="$2"
    local proof_path="$3"
    local size_bytes

    if ! size_bytes=$(get_file_size_bytes "$proof_path"); then
        return 1
    fi

    PROOF_SIZES[$proof_id]="$size_bytes"
    local current_total=${PROOF_SIZE_SUM_BYTES[$proof_type]:-0}
    PROOF_SIZE_SUM_BYTES[$proof_type]=$((current_total + size_bytes))
    PROOF_SIZE_COUNT[$proof_type]=$(( ${PROOF_SIZE_COUNT[$proof_type]:-0} + 1 ))

    echo "$size_bytes"
}

extract_stage_public_hash() {
    local proof_file="$1"
    python3 - "$proof_file" <<'PY'
import json, sys
path = sys.argv[1]
try:
    with open(path, 'r', encoding='utf-8') as handle:
        data = json.load(handle)
    items = data.get('public_inputs_hex') or []
    if not items:
        raise ValueError('public_inputs_hex 为空')
    print(items[0])
except Exception as exc:  # noqa: BLE001
    print(f"error:{exc}", file=sys.stderr)
    sys.exit(1)
PY
}

extract_stage_hash_pair() {
    local proof_file="$1"
    python3 - "$proof_file" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, 'r', encoding='utf-8') as handle:
    data = json.load(handle)
items = data.get('public_inputs_hex') or []
if len(items) < 2:
    raise SystemExit(1)
print(items[0], items[1])
PY
}

proxyzk_inference_once() {
    local client=$1
    local round=$2
    local witness=$3
    local model_file=$4
    local output_proof=$5
    shift 5
    local extra_args=("$@")
    local conv_mode="${PROXYZK_CONV_INTEGER_MODE:-auto}"
    if [[ "${conv_mode}" == "auto" ]]; then
        # 默认自动检测：若 witness 标注 integer_pipeline=true，则使用整数卷积路径
        conv_mode="$(PROXYZK_WITNESS_PATH="$witness" "${PYTHON_BIN:-python}" - <<'PY'
import json, os, sys
witness = os.environ.get("PROXYZK_WITNESS_PATH") or ""
if not witness:
    print("1")
    raise SystemExit(0)
try:
    data = json.load(open(witness, "r"))
except Exception:
    print("1")
    raise SystemExit(0)
layers = data.get("layers") or []
for layer in layers:
    attrs = layer.get("attrs") or {}
    if attrs.get("integer_pipeline") is True:
        print("1")
        raise SystemExit(0)
print("0")
PY
        )"
    fi
    if [[ "${conv_mode}" != "0" && "${conv_mode}" != "1" ]]; then
        conv_mode="1"
    fi
    local proof_system_lower
    proof_system_lower="$(echo "${PROOF_SYSTEM:-}" | tr '[:upper:]' '[:lower:]')"
    local auto_scale_flag
    auto_scale_flag="$(echo "${AUTO_SCALE_INFERENCE_K:-true}" | tr '[:upper:]' '[:lower:]')"
    local max_auto_k="${MAX_AUTO_INFERENCE_K:-20}"
    local try_k="$K"
    local status=1
    local cmd_elapsed_ms=0
    local params_regenerated_once=false

    LAST_INFERENCE_NEEDS_RESPLIT=false
    log_debug "设置 PROXYZK_CONV_INTEGER_MODE=${conv_mode} 用于推理"
    while true; do
        local cmd_label="ProxyZK inference (client=$client, round=$round, k=$try_k)"
        local cmd_start_epoch_ms=$(current_millis)
        local original_k="$K"
        K="$try_k"
        ensure_trusted_setup
        log "🕒  ${cmd_label} 开始: $(date '+%Y-%m-%d %H:%M:%S')"
        set +e
    local -a cmd_env=(
        "PROXYZK_WITNESS_PATH=$witness"
        "PROXYZK_CONV_INTEGER_MODE=$conv_mode"
    )
        if [ -n "${PROXYZK_QUANT_SCALE:-}" ]; then
            cmd_env+=("PROXYZK_QUANT_SCALE=$PROXYZK_QUANT_SCALE")
        fi
        if [ -n "${PROXYZK_WEIGHT_SCALE:-}" ]; then
            cmd_env+=("PROXYZK_WEIGHT_SCALE=$PROXYZK_WEIGHT_SCALE")
        fi
        # 注意：Flatten/Reshape/Padding 等“纯 copy 重排”层要求 PROXYZK_LAYER_HASH_LINK=copy 才能正确约束；
        # forward.rs 内部默认就是 copy，因此这里不再强行覆盖（除非用户显式设置）。
        # 量化/权重缩放默认由 generate_*_proof 选择；此处仅透传给子进程，避免和 Rust/Python 端默认值漂移。
        local strip_debug_flag
        strip_debug_flag=$(echo "${INFERENCE_STRIP_DEBUG:-true}" | tr '[:upper:]' '[:lower:]')
        local thread_cap_value=""
        if [[ "${INFERENCE_THREAD_CAP:-}" =~ ^[0-9]+$ ]] && [ "${INFERENCE_THREAD_CAP:-0}" -gt 0 ]; then
            thread_cap_value="${INFERENCE_THREAD_CAP}"
        fi
        if [[ "$strip_debug_flag" =~ ^(true|1|yes|auto)$ ]]; then
            if [ -z "${PROXYZK_STAGE_HASH_DEBUG+x}" ]; then
                cmd_env+=("PROXYZK_STAGE_HASH_DEBUG=0")
            fi
            if [ -z "${PROXYZK_STAGE_POOL_DEBUG+x}" ]; then
                cmd_env+=("PROXYZK_STAGE_POOL_DEBUG=0")
            fi
            if [ -z "${PROXYZK_CONV_TRACE_PATH+x}" ]; then
                cmd_env+=("PROXYZK_CONV_TRACE_PATH=")
            fi
        fi
        if [ -n "$thread_cap_value" ]; then
            if [ -z "${RAYON_NUM_THREADS+x}" ]; then
                cmd_env+=("RAYON_NUM_THREADS=$thread_cap_value")
            fi
            if [ -z "${HALO2_PROVER_THREADS+x}" ]; then
                cmd_env+=("HALO2_PROVER_THREADS=$thread_cap_value")
            fi
            if [ -z "${OMP_NUM_THREADS+x}" ]; then
                cmd_env+=("OMP_NUM_THREADS=$thread_cap_value")
            fi
        fi
        if [ "$proof_system_lower" = "nova-halo2" ]; then
            cmd_env+=("PROXYZK_EXTERNAL_NOVA=1")
        fi
        log_debug "推理裁剪开关(未设置则由 witness 自动决定)：PROXYZK_DISABLE_FLATTEN=${PROXYZK_DISABLE_FLATTEN:-<auto>} PROXYZK_DISABLE_PADDING=${PROXYZK_DISABLE_PADDING:-<auto>} PROXYZK_DISABLE_CONCAT=${PROXYZK_DISABLE_CONCAT:-<auto>} PROXYZK_DISABLE_SPLIT=${PROXYZK_DISABLE_SPLIT:-<auto>} PROXYZK_DISABLE_CONSTANT=${PROXYZK_DISABLE_CONSTANT:-<auto>}"
        log_debug "推理 P1 性能开关：PROXYZK_STRICT_AVGPOOL=${PROXYZK_STRICT_AVGPOOL:-0} PROXYZK_MAXPOOL_NONNEG=${PROXYZK_MAXPOOL_NONNEG:-auto}"
        env "${cmd_env[@]}" \
        "$BIN" inference \
            --params "$PARAMS_FILE" \
            --model "$model_file" \
            --witness "$witness" \
            --output "$output_proof" \
            --client "$client" \
            --round "$round" \
            "${extra_args[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
        status=${PIPESTATUS[0]}
        set -e
        cmd_elapsed_ms=$(( $(current_millis) - cmd_start_epoch_ms ))
        log "🕒  ${cmd_label} 结束: $(date '+%Y-%m-%d %H:%M:%S') (status=$status, 耗时: $(format_duration_ms $cmd_elapsed_ms))"

        local log_contains_bad_params="false"
        if tail -n 200 "$LOG_FILE" | grep -q "解析 Halo2 参数失败"; then
            log_contains_bad_params="true"
        fi

        local log_contains_not_enough="false"
        if tail -n 200 "$LOG_FILE" | grep -q "NotEnoughRowsAvailable"; then
            log_contains_not_enough="true"
        fi

        if [ $status -eq 0 ]; then
            K="$try_k"
            break
        fi

        if [ "$log_contains_bad_params" = "true" ] && [ "$params_regenerated_once" = "false" ]; then
            params_regenerated_once=true
            log_warn "检测到可信设置文件无法被当前 Halo2 解析，将重新生成 params 并重试一次: $PARAMS_FILE"
            run_trusted_setup
            continue
        fi

        if [ "$log_contains_not_enough" = "true" ]; then
            if dynamic_stage_split_enabled; then
                local auto_tile_flag
                auto_tile_flag=$(echo "${INFERENCE_AUTO_TILE_RETRY:-false}" | tr '[:upper:]' '[:lower:]')
                # 当用户禁用 tile 自动重试时：StageSpec 重切（不含 tile）无法拆分单个大 Conv 层，
                # 与其反复重切，不如直接提升 k（更快也更符合“非 tile”目标）。
                if [[ ! "$auto_tile_flag" =~ ^(1|true|yes|auto)$ ]]; then
                    if [ "$try_k" -ge "$max_auto_k" ]; then
                        log_error "检测到 NotEnoughRowsAvailable，且 INFERENCE_AUTO_TILE_RETRY=0；已达到 MAX_AUTO_INFERENCE_K=$max_auto_k，无法自动提升 k"
                        break
                    fi
                    try_k=$((try_k + 1))
                    log_warn "检测到 NotEnoughRowsAvailable，但 INFERENCE_AUTO_TILE_RETRY=0；自动将 k 提升到 $try_k 并重试（避免无效 StageSpec 重切）"
                    continue
                fi

                log_warn "检测到 NotEnoughRowsAvailable，优先触发动态 StageSpec 切分而非提升 k"
                LAST_INFERENCE_NEEDS_RESPLIT=true
                K="$original_k"
                break
            fi
            if [[ "$auto_scale_flag" =~ ^(true|1|yes)$ ]]; then
                if [ "$try_k" -ge "$max_auto_k" ]; then
                    log_error "检测到 NotEnoughRowsAvailable 但已达到 MAX_AUTO_INFERENCE_K=$max_auto_k"
                    break
                fi
                try_k=$((try_k + 1))
                log_warn "检测到 NotEnoughRowsAvailable，自动将 k 提升到 $try_k 并重试 inference"
                continue
            fi
        fi

        K="$original_k"
        break
    done

    LAST_INFERENCE_ELAPSED_MS=$cmd_elapsed_ms
    return $status
}

emit_stage_aggregation_hint() {
    local proof_type="$1"
    local client="${2:-*}"
    local round="${3:-*}"
    local proof_path="${4:-}"
    if [ "${STAGE_AGGREGATION_HINT_EMITTED:-false}" = true ]; then
        return 0
    fi
    STAGE_AGGREGATION_HINT_EMITTED=true
    local proof_dir stage_dir stage_glob
    if [ -n "$proof_path" ]; then
        proof_dir="$(dirname "$proof_path")"
    fi
    if [ -z "$proof_dir" ] || [ "$proof_dir" = "." ]; then
        proof_dir="$OUTPUT_DIR"
    fi
    stage_dir="${proof_dir}/stage_hash_records"
    local proof_prefix="${proof_dir}/${proof_type}_client${client}_round${round}"
    stage_glob="${proof_prefix}_stage*.proof"
    log "ℹ️  阶段证明/StageHash 仅作为后续聚合的基础，脚本默认不会自动触发 Nova/递归聚合。"
    log "ℹ️  若需 Nova 折叠，请设置 PROOF_SYSTEM=nova-halo2 或在阶段完成后运行: proxyzk nova-fold --stage-dir ${stage_dir}"
    log "ℹ️  若需 Halo2 聚合，请手动执行: proxyzk aggregate --proof ${stage_glob} ... （可按需追加 --params/--k 等参数）。"
    log "ℹ️  以上命令可在任意阶段证明完成后手动执行，用于将多份阶段证明组合成一个最终证明。"
}

run_inference_stage_sequence() {
    local client="$1"
    local round="$2"
    local witness="$3"
    local model_file="$4"
    local output_proof="$5"
    local stage_total="$6"
    local stage_spec_path="$7"
    local stage_mode="$8"
    shift 8

    log "  启用多阶段推理 (mode=${stage_mode}, stages=${stage_total})"
    local stage_elapsed_sum=0
    local stage_elapsed_records=()
    local last_stage_output=""
    local stage_spec_dir="${OUTPUT_DIR}/stage_specs"
    mkdir -p "$stage_spec_dir"
    local prev_output_hash=""
    local prev_stage_is_tile=false

    for ((stage_idx=0; stage_idx<stage_total; stage_idx++)); do
        local stage_path
        stage_path=$(printf "%s/inference_client%d_round%d_stage%02d.proof" "$OUTPUT_DIR" "$client" "$round" "$stage_idx")
        # 避免阶段执行失败时遗留旧文件导致误判/混淆
        rm -f "$stage_path"
        local temp_spec="${stage_spec_dir}/stage_spec_client${client}_round${round}_stage${stage_idx}.json"
        if ! extract_stage_spec_chunk "$stage_spec_path" "$stage_idx" "$temp_spec"; then
            log_error "无法从 StageSpec 中提取阶段 $stage_idx，路径: $stage_spec_path"
            return 1
        fi
        local stage_args=(--stage-spec "$temp_spec")
        local stage_is_tile=false
        if stage_spec_chunk_is_tile "$temp_spec"; then
            stage_is_tile=true
        fi
        # 逐 stage 子进程模式下，为了让阶段哈希链可拼接：
        # - 对非 tile 阶段，把上一阶段的 stage_public_inputs(第 0 列=stage output) 作为本阶段输入覆盖；
        # - Rust 端会在必要时重算本阶段线性链的输出，保证约束与输入一致。
        if [ "$stage_is_tile" = false ] && [ "$prev_stage_is_tile" = false ] && [ "$stage_idx" -gt 0 ]; then
            local prev_idx=$((stage_idx - 1))
            local prev_stage_proof
            prev_stage_proof=$(printf "%s/inference_client%d_round%d_stage%02d.proof" "$OUTPUT_DIR" "$client" "$round" "$prev_idx")
            local prev_stage_stem
            prev_stage_stem="$(basename "$prev_stage_proof")"
            prev_stage_stem="${prev_stage_stem%.*}"
            local prev_public_inputs
            prev_public_inputs=$(printf "%s/stage_hash_records/%s/stage%02d_public_inputs.json" "$OUTPUT_DIR" "$prev_stage_stem" "$prev_idx")
            if [ -f "$prev_public_inputs" ]; then
                stage_args+=(--stage-input-public-inputs "$prev_public_inputs")
            else
                log_warn "[stage] 未找到上一阶段 public_inputs，跳过输入覆盖: $prev_public_inputs"
            fi
        fi

        local stage_target_k="$K"
        if stage_k_override=$(stage_k_for_index "$stage_idx"); then
            stage_target_k="$stage_k_override"
            log "     ↳ 阶段 $((stage_idx + 1)) 使用 k=${stage_target_k}"
        else
            log "     ↳ 阶段 $((stage_idx + 1)) 使用默认 k=${stage_target_k}"
        fi
        local saved_k="$K"
        K="$stage_target_k"
        if ! proxyzk_inference_once "$client" "$round" "$witness" "$model_file" "$stage_path" "${stage_args[@]}"; then
            K="$saved_k"
            if [ "${LAST_INFERENCE_NEEDS_RESPLIT:-false}" = true ]; then
                log_warn "阶段 $stage_idx 超出当前 k 限制，需要重新切分 StageSpec"
                return 200
            fi
            log_error "阶段 $stage_idx 推理失败"
            return 1
        fi
        K="$saved_k"
        stage_elapsed_sum=$((stage_elapsed_sum + LAST_INFERENCE_ELAPSED_MS))
        stage_elapsed_records+=("${stage_idx}:${stage_target_k}:${LAST_INFERENCE_ELAPSED_MS}")
        log "     ↳ 阶段 $((stage_idx + 1)) 完成，耗时: $(format_duration_ms $LAST_INFERENCE_ELAPSED_MS)"
        last_stage_output="$stage_path"
        local hash_pair
        if hash_pair=$(extract_stage_hash_pair "$stage_path" 2>/dev/null); then
            local current_output_hash="${hash_pair%% *}"
            local current_input_hash="${hash_pair##* }"
            # tile 阶段（同一层拆多个 tile）不具备“前一阶段输出=后一阶段输入”的线性链语义；
            # Rust 端也会在 tile 阶段清空 previous_output_hash，因此脚本侧同样跳过链校验并重置 prev_output_hash。
            if [ "$stage_is_tile" = true ]; then
                prev_output_hash=""
                prev_stage_is_tile=true
            else
                if [ "$prev_stage_is_tile" = false ] && [ -n "$prev_output_hash" ] && [ "$current_input_hash" != "$prev_output_hash" ]; then
                    log_error "阶段 $stage_idx 输入哈希与上一阶段输出不一致 (prev=${prev_output_hash}, current=${current_input_hash})"
                    return 1
                fi
                prev_output_hash="$current_output_hash"
                prev_stage_is_tile=false
            fi
        fi
    done

    if [ -z "$last_stage_output" ]; then
        log_error "多阶段推理未生成任何阶段文件"
        return 1
    fi

    cp "$last_stage_output" "$output_proof"
    log "  最终阶段输出复制到: $output_proof"
    emit_stage_aggregation_hint "inference" "$client" "$round" "$output_proof"
    write_stage_duration_report "inference" "$client" "$round" "${stage_elapsed_records[@]}"
    local proof_id="inference_c${client}_r${round}"
    PROOF_TIMES[$proof_id]=$stage_elapsed_sum
    local proof_size_bytes
    if proof_size_bytes=$(record_proof_size "inference" "$proof_id" "$output_proof"); then
        log "📦 推理证明大小: $(format_bytes $proof_size_bytes)"
    fi
    log "✅ 多阶段推理完成 (阶段数: $stage_total，累计耗时: $(format_duration_ms $stage_elapsed_sum))"
    return 0
}

run_nova_fold_cli() {
    local stage_dir="$1"
    local proof_system_lower="$2"
    if [ "$proof_system_lower" != "nova-halo2" ]; then
        return 0
    fi
    if [ ! -d "$stage_dir" ]; then
        log_error "[nova] 阶段目录不存在，无法折叠: $stage_dir"
        return 1
    fi
    log "[nova] 触发 Nova 折叠: $stage_dir"
    set +e
    "$BIN" nova-fold --stage-dir "$stage_dir" 2>&1 | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    set -e
    if [ $status -ne 0 ]; then
        log_error "[nova] 折叠失败 (stage_dir=$stage_dir)，保留阶段证明供排查"
        return 1
    fi
    log "[nova] 折叠完成 (stage_dir=$stage_dir)"
    return 0
}

post_inference_stage_report() {
    local proof_path="$1"
    local proof_system_lower="$2"
    if [ -z "$proof_path" ]; then
        return 0
    fi
    local proof_dir
    proof_dir="$(dirname "$proof_path")"
    if [ -z "$proof_dir" ]; then
        proof_dir="."
    fi
    local stage_root="${proof_dir}/stage_hash_records"
    local proof_base
    proof_base="$(basename "$proof_path")"
    local proof_stem="${proof_base%.*}"
    local stage_dir="${stage_root}/${proof_stem}"
    if [ ! -d "$stage_dir" ]; then
        stage_dir="$stage_root"
    fi
    if [ ! -d "$stage_dir" ]; then
        if [ "$proof_system_lower" = "nova-halo2" ]; then
            log_error "[nova] 期望阶段目录 ${stage_dir} (proof=${proof_path})，但未找到"
            return 1
        fi
        return 0
    fi
    local manifest="${stage_dir}/manifest.json"
    if [ ! -f "$manifest" ]; then
        if [ "$proof_system_lower" = "nova-halo2" ]; then
            log_error "[nova] 阶段目录 ${stage_dir} 缺少 manifest.json（请确保推理时启用阶段记录：PROXYZK_STAGE_HASH_SCOPE=full，并避免脚本逐段 stage 执行）"
            return 1
        fi
        return 0
    fi

    local manifest_meta
    if manifest_meta=$(python3 - "$manifest" <<'PY'
import json, sys, pathlib
path = pathlib.Path(sys.argv[1])
with path.open('r', encoding='utf-8') as handle:
    data = json.load(handle)
stages = data.get("stages") or []
proof_system = data.get("proof_system") or ""
chain = data.get("chain_summary") or {}
initial_hash = chain.get("initial_input_hash") or ""
final_hash = chain.get("final_output_hash") or ""
print(f"{len(stages)}|{proof_system}|{initial_hash}|{final_hash}")
PY
    ); then
        local stage_count manifest_system manifest_initial manifest_final
        IFS='|' read -r stage_count manifest_system manifest_initial manifest_final <<< "$manifest_meta"
        if [ -z "$stage_count" ]; then stage_count="?"; fi
        log "  [stage] manifest=${manifest} (stages=${stage_count}, proof_system=${manifest_system:-unknown})"
        if [ -n "$manifest_initial" ] || [ -n "$manifest_final" ]; then
            log "  [stage] chain: initial=${manifest_initial:-N/A} → final=${manifest_final:-N/A}"
        fi
    else
        log_warn "[stage] 无法解析 manifest: ${manifest}"
    fi

    local nova_fold_json="${stage_dir}/nova_fold.json"
    if [ "$proof_system_lower" = "nova-halo2" ] && [ ! -f "$nova_fold_json" ]; then
        run_nova_fold_cli "$stage_dir" "$proof_system_lower" || true
    fi
    if [ "$proof_system_lower" = "nova-halo2" ]; then
        if [ -f "$nova_fold_json" ]; then
            local nova_meta
            if nova_meta=$(python3 - "$nova_fold_json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
with path.open('r', encoding='utf-8') as handle:
    data = json.load(handle)
proof_bytes = data.get("compressed_proof_bytes") or 0
final_state = data.get("final_state_hex") or ""
initial_state = data.get("initial_state_hex") or ""
proof_path = data.get("compressed_proof_path") or ""
print(f"{proof_bytes}|{initial_state}|{final_state}|{proof_path}")
PY
            ); then
                local proof_bytes initial_state final_state proof_bin
                IFS='|' read -r proof_bytes initial_state final_state proof_bin <<< "$nova_meta"
                log "  [nova] 折叠产物: proof=${proof_bin:-${nova_fold_json}} (bytes=${proof_bytes:-0})"
                log "  [nova] 状态链: ${initial_state:-?} → ${final_state:-?}"
            else
                log_warn "  [nova] 解析 ${nova_fold_json} 失败"
            fi
        else
            log_warn "  [nova] 未检测到 nova_fold.json (stage_dir=${stage_dir})"
        fi
    elif [ -f "$nova_fold_json" ]; then
        log_debug "  [nova] 检测到折叠产物但当前 PROOF_SYSTEM=${proof_system_lower}"
    fi
    return 0
}

proof_type_label() {
    local proof_type="$1"
    case "$proof_type" in
        training) echo "训练" ;;
        inference) echo "推理" ;;
        mutual) echo "互学习" ;;
        dp) echo "DP" ;;
        *) echo "$proof_type" ;;
    esac
}

# 开始计时
start_timer() {
    local timer_name=$1
    OPERATION_TIMES["${timer_name}_start"]=$(current_millis)
    log_debug "开始计时: ${timer_name}"
}

# 结束计时并记录
end_timer() {
    local timer_name=$1
    local start_time=${OPERATION_TIMES["${timer_name}_start"]}
    if [ -z "$start_time" ]; then
        return
    fi
    local end_time=$(current_millis)
    local duration=$((end_time - start_time))
    OPERATION_TIMES["${timer_name}_duration"]=$duration
    log "⏱️  ${timer_name} 耗时: $(format_duration_ms $duration)"
}

# 显示时间统计摘要
show_time_summary() {
    local total_time_ms=$(( $(current_millis) - SCRIPT_START_TIME_MS ))

    echo ""
    log "========================================="
    log "⏱️  时间统计摘要"
    log "========================================="

    # 显示各操作耗时
    for key in "${!OPERATION_TIMES[@]}"; do
        if [[ $key == *"_duration" ]]; then
            local op_name=${key%_duration}
            local duration=${OPERATION_TIMES[$key]}
            log "  ${op_name}: $(format_duration_ms $duration)"
        fi
    done

    # 显示证明生成详细统计
    if [ ${#PROOF_TIMES[@]} -gt 0 ]; then
        log ""
        log "证明生成详细统计:"
        local total_proof_time=0
        local proof_count=0

        for key in "${!PROOF_TIMES[@]}"; do
            local duration=${PROOF_TIMES[$key]}
            log "  ${key}: $(format_duration_ms $duration)"
            total_proof_time=$((total_proof_time + duration))
            proof_count=$((proof_count + 1))
        done

        if [ $proof_count -gt 0 ]; then
            local avg_time=$((total_proof_time / proof_count))
            log ""
            log "  证明总数: $proof_count"
            log "  证明总耗时: $(format_duration_ms $total_proof_time)"
            log "  平均耗时: $(format_duration_ms $avg_time)"
        fi
    fi

    if [ ${#PROOF_SIZE_SUM_BYTES[@]} -gt 0 ]; then
        log ""
        log "证明大小统计:"
        local -a ordered_types=(training inference mutual dp)
        local -A printed=()
        local overall_total=0
        local overall_count=0

        for proof_type in "${ordered_types[@]}"; do
            local count=${PROOF_SIZE_COUNT[$proof_type]:-0}
            if [ "$count" -le 0 ]; then
                continue
            fi
            printed[$proof_type]=1
            local total_bytes=${PROOF_SIZE_SUM_BYTES[$proof_type]:-0}
            local avg_bytes=$((total_bytes / count))
            local label=$(proof_type_label "$proof_type")
            log "  ${label} (×${count}): 总计 $(format_bytes $total_bytes)，平均 $(format_bytes $avg_bytes)"
            overall_total=$((overall_total + total_bytes))
            overall_count=$((overall_count + count))
        done

        for proof_type in "${!PROOF_SIZE_SUM_BYTES[@]}"; do
            if [ -n "${printed[$proof_type]:-}" ]; then
                continue
            fi
            local count=${PROOF_SIZE_COUNT[$proof_type]:-0}
            if [ "$count" -le 0 ]; then
                continue
            fi
            local total_bytes=${PROOF_SIZE_SUM_BYTES[$proof_type]:-0}
            local avg_bytes=$((total_bytes / count))
            local label=$(proof_type_label "$proof_type")
            log "  ${label} (×${count}): 总计 $(format_bytes $total_bytes)，平均 $(format_bytes $avg_bytes)"
            overall_total=$((overall_total + total_bytes))
            overall_count=$((overall_count + count))
        done

        if [ "$overall_count" -gt 0 ]; then
            local overall_avg=$((overall_total / overall_count))
            log "  总体 (×${overall_count}): 合计 $(format_bytes $overall_total)，平均 $(format_bytes $overall_avg)"
        fi
    fi

    log ""
    log "  脚本总运行时间: $(format_duration_ms $total_time_ms)"
    log "========================================="

    # 记录日志文件位置
    if [ "$ENABLE_LOG" = "true" ]; then
        log ""
        log "📝 详细日志已保存到: $LOG_FILE"
        log "💡 查看日志: cat $LOG_FILE"
        log "💡 实时监控: tail -f $LOG_FILE"
    fi
}

show_help() {
    cat << 'HELPDOC'
🚀 ProxyZK 证明生成脚本（支持递归默克尔树聚合）

用法（支持以下任意方式）:
  方式1: bash zk_run.sh ACTION=help
  方式2: ACTION=help bash zk_run.sh
  方式3: ./zk_run.sh ACTION=help

选项:
  ACTION=<action>           操作: help|compile|prove|verify|list|full|aggregate|demo|logs
  PROOF_TYPE=<type>         证明类型: training|dp|inference|mutual|all
  PROOF_DIR=<dir>           输入目录 (默认: model/proof)
  OUTPUT_DIR=<dir>          输出目录 (默认: ./proofs)
  LOG_DIR=<dir>             日志目录 (默认: ./logs)
  LOG_FILE=<file>           日志文件路径 (默认: 自动生成时间戳)
  ENABLE_LOG=<bool>         是否启用日志存储 (默认: true)
  LOG_LEVEL=<level>         日志级别: DEBUG|INFO|WARNING|ERROR (默认: INFO)
  MAX_LOG_FILES=<n>         保留的最大日志文件数 (默认: 10)
  FEATURES=<csv>            cargo features（例如: gpu_icicle_fft,with_rust_kzg）
  N_CLIENTS=<n>             客户端数量 (默认: 4)
  N_ROUNDS=<n>              训练轮次 (默认: 2)
  K=<n>                     电路大小 (默认: 10)
  ENABLE_AGGREGATION=<bool> 是否启用递归聚合 (默认: false)
  AGGREGATION_PATTERN=<str> 聚合文件匹配模式 (默认: *.proof)
  AGGREGATION_FULL_RECURSIVE=<auto|true|false>
                           聚合时是否自动加 --full-recursive（默认: auto）
  INFERENCE_STAGE_BOUNDARIES="layer_a,layer_b"  推理阶段分界（多阶段自动运行）
  INFERENCE_STAGE_EACH_LAYER=<bool>              按层拆分阶段 (true/false)
  INFERENCE_FORCE_EACH_LAYER=<bool>              无 StageSpec/patch 时强制每层阶段
  INFERENCE_AUTO_SAFE_CHUNK=<bool>               无 StageSpec/patch 时自动按 chunk 拆分 (默认: true)
  INFERENCE_SAFE_CHUNK_SIZE=<n>                  自动拆分 chunk 大小 (默认: 4)
  INFERENCE_PATCH_PER_LAYER=<bool>               patch_index 存在时每层再拆 patch (默认: false)
  INFERENCE_AUTO_PATCH_INDEX=<bool>              自动探测并附加 patch_index (默认: false)
  INFERENCE_THREAD_CAP=<n>                       限制 Halo2/Rayon 线程数 (默认: 8, 0 表示不限制)
  INFERENCE_STRIP_DEBUG=<bool>                   自动关闭 Stage/Conv 调试输出 (默认: true)
  PROXYZK_CONV_BLOCK=<n>                         控制单次卷积约束的 chunk 行数 (默认: 32)
  PROXYZK_GPU_BACKEND=icicle + PROXYZK_ICICLE_NTT=1  启用 ICICLE NTT/FFT（需要 FEATURES=gpu_icicle_fft）

证明类型说明:
  training   - 训练过程证明（使用 weights_old, gradients, weights_new）
  dp         - 差分隐私证明（使用 dp_noise）
  inference  - 推理证明（使用 ONNX + input）
  mutual     - 互学习证明（使用 teacher_logits, noisy_logits）
  all        - 生成所有类型证明

操作说明:
  help       - 显示此帮助信息
  compile    - 编译ProxyZK项目
  prove      - 生成证明
  verify     - 验证已生成的证明
  list       - 列出可用的输入文件
  full       - 执行完整流程（编译+生成+验证+聚合）
  aggregate  - 递归聚合已生成的证明
  demo       - 演示递归默克尔树聚合（不依赖实际证明文件）
  logs       - 显示日志管理信息

🌳 递归聚合功能:
  ✅ 支持任意数量证明的递归聚合
  ✅ 使用默克尔树结构进行层级聚合
  ✅ 支持 full-recursive(snark-in-snark) 自动切换（满足前提时）
  ✅ 自动计算聚合层数和默克尔根
  ✅ 生成聚合证明文件
  ✅ 可与证明生成流程自动衔接

递归聚合工作流程:
  1. 生成多个独立证明
  2. 为每个证明创建哈希值（默克尔树叶子节点）
  3. 第一层：两两配对聚合
  4. 继续聚合直到只剩一个根节点
  5. 生成包含默克尔根的聚合证明
  （若启用 full-recursive，则输出外层递归 SNARK artifact）

日志功能:
  ✅ 自动保存所有运行日志到文件
  ✅ 支持日志级别控制（DEBUG/INFO/WARNING/ERROR）
  ✅ 自动清理旧日志（保留最近N个）
  ✅ 同时输出到终端和文件
  ✅ 包含时间戳和操作类型
  ✅ 记录完整的时间统计信息

日志文件命名格式:
  logs/zk_run_YYYYMMDD_HHMMSS.log

Python训练输出文件格式:
  ${PROOF_DIR}/model_client{rank}_round{r}.onnx
  ${PROOF_DIR}/input_client{rank}_round{r}.json
  ${PROOF_DIR}/calibration_client{rank}_round{r}.json
  ${PROOF_DIR}/round_{r}_client_{rank}_gradients.json
  ${PROOF_DIR}/round_{r}_client_{rank}_weights_old.json
  ${PROOF_DIR}/round_{r}_client_{rank}_weights_new.json
  ${PROOF_DIR}/round_{r}_client_{rank}_message.json

示例:
  # 显示帮助
  bash zk_run.sh ACTION=help

  # 列出可用文件
  bash zk_run.sh ACTION=list

  # 编译项目
  bash zk_run.sh ACTION=compile

  # 生成训练证明
  bash zk_run.sh ACTION=prove PROOF_TYPE=training

  # 生成所有类型证明并自动聚合
  bash zk_run.sh ACTION=full PROOF_TYPE=all ENABLE_AGGREGATION=true

  # 对已生成的证明进行递归聚合
  bash zk_run.sh ACTION=aggregate

  # 强制 full-recursive 聚合（需先 FEATURES=recursive_snark 编译，且 leaf=poseidon+source.params）
  bash zk_run.sh ACTION=aggregate AGGREGATION_FULL_RECURSIVE=true

  # 演示递归默克尔树聚合（3个证明）
  bash zk_run.sh ACTION=demo

  # 演示递归聚合（10个证明）
  bash zk_run.sh ACTION=demo N_CLIENTS=5 N_ROUNDS=2

  # 查看日志管理信息
  bash zk_run.sh ACTION=logs

  # 使用DEBUG日志级别
  bash zk_run.sh ACTION=prove LOG_LEVEL=DEBUG

  # 查看最新日志
  cat logs/zk_run_*.log | tail -100

  # 实时监控日志
  tail -f logs/zk_run_*.log
HELPDOC
}

compile_project() {
    log "编译ProxyZK项目..."
    start_timer "编译项目"

    cd "$PROJECT_ROOT"
    if [ ! -f "Cargo.toml" ]; then
        log_error "未找到 Cargo.toml，请确保在正确的项目目录中"
        return 1
    fi

    mkdir -p "$LOCAL_TARGET_DIR" "$LOCAL_TMP_DIR" "$(dirname "$BIN")"
    local cargo_env=(env \
        "CARGO_TARGET_DIR=$LOCAL_TARGET_DIR" \
        "CARGO_TARGET_TMPDIR=$LOCAL_TMP_DIR" \
        "TMPDIR=$LOCAL_TMP_DIR" \
        "RUSTC_TMPDIR=$LOCAL_TMP_DIR"
    )

    # 防止 cargo build 失败时误用旧二进制：先删除目标文件，确保本次构建必须产出新 bin。
    local built_bin="$LOCAL_TARGET_DIR/release/$(basename "$BIN")"
    rm -f "$built_bin"

    set +e
    if [ -n "$FEATURES" ]; then
        log_debug "运行 cargo build --release --features \"$FEATURES\" (目标: $LOCAL_TARGET_DIR)"
        "${cargo_env[@]}" cargo build --release --features "$FEATURES" 2>&1 | tee -a "$LOG_FILE"
    else
        log_debug "运行 cargo build --release (目标: $LOCAL_TARGET_DIR)"
        "${cargo_env[@]}" cargo build --release 2>&1 | tee -a "$LOG_FILE"
    fi
    local build_status=${PIPESTATUS[0]}
    set -e

    if [ "$build_status" -ne 0 ]; then
        log_error "cargo build 失败 (status=$build_status)，请修复后再继续"
        return 1
    fi

    if [ ! -f "$built_bin" ]; then
        log_error "编译完成但未找到二进制文件: $built_bin"
        return 1
    fi

    cp "$built_bin" "$BIN"
    chmod +x "$BIN"

    end_timer "编译项目"
    log "✅ 编译完成并已同步二进制: $BIN"

    run_dp_fixture_test
    PROJECT_COMPILED=true
}

maybe_auto_compile() {
    local flag="$(echo "${AUTO_COMPILE_BEFORE_PROVE:-true}" | tr '[:upper:]' '[:lower:]')"
    if [ "$PROJECT_COMPILED" = "true" ]; then
        log_debug "本轮已编译过 ProxyZK，跳过自动编译"
        return 0
    fi
    if [[ "$flag" =~ ^(true|1|yes)$ ]]; then
        log "AUTO_COMPILE_BEFORE_PROVE=${AUTO_COMPILE_BEFORE_PROVE}，先执行编译以确保二进制最新"
        compile_project
        return 0
    fi
    if ! check_binary >/dev/null 2>&1; then
        log_warn "检测到 ProxyZK 二进制缺失或不可执行，强制执行编译"
        compile_project
    fi
}

run_dp_fixture_test() {
    local flag="$(echo "${RUN_DP_TESTS:-true}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$flag" =~ ^(false|0|no)$ ]]; then
        log_debug "RUN_DP_TESTS=${RUN_DP_TESTS}，跳过 DP fixture 测试"
        return 0
    fi
    if [ "$DP_TESTS_RAN" = "true" ]; then
        log_debug "DP fixture 测试已执行，跳过重复运行"
        return 0
    fi

    log "运行 DP fixture 测试 (cargo test --test dp_fixture)..."
    start_timer "dp_fixture_test"
    cd "$PROJECT_ROOT" || return 1

    mkdir -p "$LOCAL_TARGET_DIR" "$LOCAL_TMP_DIR"
    local cargo_env=(env \
        "CARGO_TARGET_DIR=$LOCAL_TARGET_DIR" \
        "CARGO_TARGET_TMPDIR=$LOCAL_TMP_DIR" \
        "TMPDIR=$LOCAL_TMP_DIR" \
        "RUSTC_TMPDIR=$LOCAL_TMP_DIR" \
        "CARGO_INCREMENTAL=0" \
        "PROXYZK_VERBOSE=${PROXYZK_VERBOSE:-0}"
    )

    set +e
    if [ -n "$FEATURES" ]; then
        "${cargo_env[@]}" cargo test --test dp_fixture --features "$FEATURES" 2>&1 | tee -a "$LOG_FILE"
    else
        "${cargo_env[@]}" cargo test --test dp_fixture 2>&1 | tee -a "$LOG_FILE"
    fi
    local status=${PIPESTATUS[0]}
    set -e

    if [ $status -ne 0 ]; then
        log_error "DP fixture 测试失败，请修复后再继续流程"
        exit $status
    fi

    DP_TESTS_RAN=true
    end_timer "dp_fixture_test"
    log "✅ DP fixture 测试通过"
}

check_binary() {
    if [ ! -x "${BIN:-}" ]; then
        if ! auto_resolve_binary; then
            log_error "ProxyZK 二进制文件不存在: ${BIN:-<未设置>}"
            log "请先执行: ACTION=compile bash zk_run.sh 或手动设置 BIN=/path/to/proxyzk"
            return 1
        fi
    fi
    log_debug "二进制文件检查通过: $BIN"
    return 0
}

check_file_exists() {
    local file="$1"
    if [ ! -f "$file" ]; then
        log_warn "文件不存在: $file"
        return 1
    fi
    log_debug "文件检查通过: $file"
    return 0
}

abs_path_safe() {
    local input="$1"
    if [ -z "$input" ]; then
        echo ""
        return 1
    fi
    if [[ "$input" = /* ]]; then
        printf '%s\n' "$input"
        return 0
    fi
    local dir_part
    dir_part=$(dirname "$input")
    local base_part
    base_part=$(basename "$input")
    if [ -z "$dir_part" ] || [ "$dir_part" = "." ]; then
        dir_part="."
    fi
    if ! dir_part=$(cd "$dir_part" 2>/dev/null && pwd); then
        return 1
    fi
    printf '%s/%s\n' "$dir_part" "$base_part"
    return 0
}

ensure_stage_spec_exists() {
    local spec_path="$1"
    local witness_path="$2"
    local mode="${3:-inference}"
    # 全局跳过 StageSpec 重建（用户显式要求）
    if [[ "${KEEP_STAGE_SPEC:-${INFERENCE_KEEP_STAGE_SPEC:-${PROXYZK_KEEP_STAGE_SPEC:-0}}}" =~ ^(1|true|yes)$ ]]; then
        return 0
    fi
    if [ -z "$spec_path" ] || [ -z "$witness_path" ]; then
        log_error "ensure_stage_spec_exists 需要 StageSpec 与 witness 路径"
        return 1
    fi
    local rebuild_flag="false"
    if [ "$mode" = "inference" ]; then
        rebuild_flag=$(echo "${INFERENCE_STAGE_FORCE_REBUILD:-false}" | tr '[:upper:]' '[:lower:]')
        if [ -z "${INFERENCE_STAGE_MAX_K:-}" ] && [[ "$K" =~ ^[0-9]+$ ]]; then
            export INFERENCE_STAGE_MAX_K="$K"
        fi
        if [ -z "${PROXYZK_STAGE_MAX_K:-}" ] && [[ "$K" =~ ^[0-9]+$ ]]; then
            export PROXYZK_STAGE_MAX_K="$K"
        fi
        # 若强制重建，则清理输出目录的 stage_specs 缓存，避免复用旧的一段式切分
        if [[ "$rebuild_flag" =~ ^(1|true|yes|force|rebuild)$ ]] || [[ "${INFERENCE_STAGE_PURGE_CACHE_ON_REBUILD:-true}" =~ ^(1|true|yes|on)$ ]]; then
            rm -rf "${OUTPUT_DIR}/stage_specs" "${PROJECT_ROOT}/model/proofs/stage_specs" 2>/dev/null || true
        fi
    fi
    if [[ "$rebuild_flag" =~ ^(1|true|yes|force|rebuild)$ ]] && [ -f "$spec_path" ]; then
        log_warn "[stage] INFERENCE_STAGE_FORCE_REBUILD 启用，移除旧 StageSpec: $spec_path"
        rm -f "$spec_path"
    fi
    if [ -f "$spec_path" ]; then
        # 若 StageSpec 明显过粗（例如 chunk=1 但只生成了 2 段），允许自动重建，
        # 否则很容易在固定 k 下把多层合并进同一证明导致 NotEnoughRowsAvailable。
        local existing_chunks
        existing_chunks="$(stage_spec_chunk_count "$spec_path")"
        local existing_total
        existing_total="$(stage_spec_total_layers "$spec_path")"
        local expected_chunk_arg="${INFERENCE_STAGE_CHUNK:-}"
        if [ -z "$expected_chunk_arg" ]; then
            local force_each_flag_local
            force_each_flag_local=$(echo "${INFERENCE_FORCE_EACH_LAYER:-false}" | tr '[:upper:]' '[:lower:]')
            if [[ "$force_each_flag_local" =~ ^(true|1|yes|force)$ ]]; then
                expected_chunk_arg=1
            fi
        fi
        local expected_chunks_min=0
        if [[ "$expected_chunk_arg" =~ ^[0-9]+$ ]] && [ "$expected_chunk_arg" -gt 0 ] && [ "$existing_total" -gt 0 ]; then
            expected_chunks_min=$(( (existing_total + expected_chunk_arg - 1) / expected_chunk_arg ))
        fi
        if should_refresh_stage_spec_dynamic "$spec_path" "$mode" \
            || { [ "$expected_chunks_min" -gt 0 ] && [ "$existing_chunks" -gt 0 ] && [ "$existing_chunks" -lt "$expected_chunks_min" ]; }; then
            log_warn "[stage] StageSpec (${spec_path}) 已过期，准备重新生成"
            rm -f "$spec_path"
        else
            # 保留用户提供的 StageSpec，即便缺少 tile 也不强制重建
            return 0
        fi
    fi
    log_warn "[stage] StageSpec 不存在，尝试自动生成: $spec_path"
    if ! check_binary >/dev/null 2>&1; then
        return 1
    fi
    mkdir -p "$(dirname "$spec_path")"
    local chunk_arg=""
    local force_each_flag="false"
    local safe_chunk=4
    local ppl_flag="true"
    if [ "$mode" = "training" ]; then
        chunk_arg="${TRAINING_STAGE_CHUNK:-}"
        force_each_flag=$(echo "${TRAINING_FORCE_EACH_LAYER:-false}" | tr '[:upper:]' '[:lower:]')
        safe_chunk="${TRAINING_SAFE_CHUNK_SIZE:-4}"
        ppl_flag=$(echo "${TRAINING_PATCH_PER_LAYER:-true}" | tr '[:upper:]' '[:lower:]')
    else
        chunk_arg="${INFERENCE_STAGE_CHUNK:-}"
        force_each_flag=$(echo "${INFERENCE_FORCE_EACH_LAYER:-false}" | tr '[:upper:]' '[:lower:]')
        safe_chunk="${INFERENCE_SAFE_CHUNK_SIZE:-4}"
        ppl_flag=$(echo "${INFERENCE_PATCH_PER_LAYER:-false}" | tr '[:upper:]' '[:lower:]')
    fi
    if [ -z "$chunk_arg" ]; then
        if [[ "$force_each_flag" =~ ^(true|1|yes|force)$ ]]; then
            chunk_arg=1
        else
            chunk_arg="$safe_chunk"  # 保持较小安全值，允许自动 tile 再细分
        fi
    fi
    local stage_cmd=()
    local try_python=false
    if [ "$mode" = "inference" ] && should_use_python_inference_stage_spec; then
        try_python=true
    fi
    if [ "$try_python" = true ]; then
        if emit_inference_stage_spec_python "$witness_path" "$spec_path"; then
            return 0
        fi
        log_warn "[stage] Python StageSpec 生成失败，回退到 proxyzk stage-spec"
    fi
    stage_cmd=("$BIN" stage-spec --witness "$witness_path" --output "$spec_path")
    if [[ "$chunk_arg" =~ ^[0-9]+$ ]] && [ "$chunk_arg" -gt 0 ]; then
        stage_cmd+=(--stage-chunk "$chunk_arg")
    fi
    if [[ "$ppl_flag" =~ ^(true|1|yes|auto)$ ]]; then
        stage_cmd+=(--patch-per-layer)
    fi
    if "${stage_cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"; then
        log "[stage] 已自动生成 StageSpec: $spec_path"
        return 0
    else
        log_error "[stage] 自动生成 StageSpec 失败: $spec_path"
        return 1
    fi
}

should_use_training_stage_spec() {
    local flag
    flag=$(echo "${TRAINING_STAGE_SPEC_ENABLED:-true}" | tr '[:upper:]' '[:lower:]')
    [[ "$flag" =~ ^(1|true|yes|auto)$ ]]
}

dynamic_stage_split_enabled() {
    local flag
    # 默认关闭动态切分，只有用户显式开启才启用
    flag=$(echo "${INFERENCE_DYNAMIC_STAGE_SPLIT:-false}" | tr '[:upper:]' '[:lower:]')
    [[ "$flag" =~ ^(1|true|yes|auto)$ ]]
}

get_dynamic_stage_target_k() {
    local target=""
    if [ -n "${INFERENCE_STAGE_MAX_K:-}" ]; then
        target="$INFERENCE_STAGE_MAX_K"
    elif [ -n "${PROXYZK_STAGE_MAX_K:-}" ]; then
        target="$PROXYZK_STAGE_MAX_K"
    else
        target="$K"
    fi
    if [[ "$target" =~ ^[0-9]+$ ]] && [ "$target" -gt 0 ]; then
        printf '%s\n' "$target"
        return 0
    fi
    return 1
}

stage_spec_meta_field() {
    local spec_path="$1"
    local field="$2"
    if [ ! -f "$spec_path" ]; then
        return 2
    fi
    python3 - "$spec_path" "$field" <<'PY'
import json, sys
path, field = sys.argv[1], sys.argv[2]
try:
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
except Exception:
    sys.exit(3)
meta = data.get("stage_meta") or {}
if field not in meta:
    sys.exit(2)
value = meta[field]
if isinstance(value, (int, float)):
    print(value)
elif isinstance(value, str):
    print(value)
else:
    print(json.dumps(value, ensure_ascii=False))
PY
}

stage_spec_k_hint() {
    stage_spec_meta_field "$1" "k_hint"
}

stage_spec_missing_tile() {
    # 视为已包含 tile，返回 0 表示“无需重建”
    return 0
}

should_refresh_stage_spec_dynamic() {
    # 默认不自动刷新；需要重建时由调用方显式 rm，或通过 chunk/k_hint 检测触发。
    return 1
}

maybe_enable_dynamic_stage_split() {
    local witness_path="$1"
    if ! dynamic_stage_split_enabled; then
        return 0
    fi
    export INFERENCE_STAGE_SPEC_BACKEND="python"
    local target_k
    if ! target_k=$(get_dynamic_stage_target_k); then
        target_k="$K"
    fi
    if [ -z "${INFERENCE_STAGE_MAX_K:-}" ]; then
        export INFERENCE_STAGE_MAX_K="$target_k"
    fi
    if [ -z "${PROXYZK_STAGE_MAX_K:-}" ]; then
        export PROXYZK_STAGE_MAX_K="$target_k"
    fi
    if [ -z "${PROXYZK_STAGE_TILE_ROW_CHUNK:-}" ]; then
        export PROXYZK_STAGE_TILE_ROW_CHUNK=64
    fi
    if [ -z "${PROXYZK_STAGE_TILE_COL_CHUNK:-}" ]; then
        export PROXYZK_STAGE_TILE_COL_CHUNK=64
    fi
    if [ -z "${PROXYZK_STAGE_ROW_SCALE:-}" ]; then
        export PROXYZK_STAGE_ROW_SCALE=1.8
    fi
    if [ -z "${PROXYZK_STAGE_ROW_OVERHEAD:-}" ]; then
        export PROXYZK_STAGE_ROW_OVERHEAD=8192
    fi
    if [ -z "${PROXYZK_STAGE_ROW_MIN:-}" ]; then
        export PROXYZK_STAGE_ROW_MIN=4096
    fi
    # 不强制覆盖 INFERENCE_PATCH_PER_LAYER；由用户/默认值控制
    if [ -z "${AUTO_SCALE_INFERENCE_K:-}" ] || [[ "$(echo "${AUTO_SCALE_INFERENCE_K:-}" | tr '[:upper:]' '[:lower:]')" =~ ^(1|true|yes|auto)$ ]]; then
        export AUTO_SCALE_INFERENCE_K=false
    fi
    local stage_multi_flag
    stage_multi_flag=$(echo "${INFERENCE_STAGE_SPEC_MULTI:-auto}" | tr '[:upper:]' '[:lower:]')
    if [ "$stage_multi_flag" = "auto" ]; then
        export INFERENCE_STAGE_SPEC_MULTI=true
    fi
    if [ -n "$witness_path" ]; then
        local stage_path="${witness_path%.json}_stage_spec.json"
        if [ -f "$stage_path" ] && should_refresh_stage_spec_dynamic "$stage_path" "inference"; then
            log_warn "[stage] 现有 StageSpec 与目标 k 不匹配，移除: $stage_path"
            rm -f "$stage_path"
        fi
        if [ -z "${INFERENCE_STAGE_SPEC_PATH:-}" ]; then
            local stage_abs
            if stage_abs=$(abs_path_safe "$stage_path"); then
                export INFERENCE_STAGE_SPEC_PATH="$stage_abs"
            else
                export INFERENCE_STAGE_SPEC_PATH="$stage_path"
            fi
        fi
    fi
}

apply_dynamic_stage_retry() {
    local witness_path="$1"
    local stage_spec_path="$2"
    local target_k="$3"
    if [ -z "$stage_spec_path" ] && [ -n "$witness_path" ]; then
        stage_spec_path="${witness_path%.json}_stage_spec.json"
    fi
    if [ -z "$stage_spec_path" ] || [ -z "$target_k" ]; then
        return 1
    fi
    export INFERENCE_STAGE_MAX_K="$target_k"
    export PROXYZK_STAGE_MAX_K="$target_k"
    # 若仍然不足，逐步启用/收紧 tile，把大层再细分为更多阶段
    local auto_tile_flag
    auto_tile_flag=$(echo "${INFERENCE_AUTO_TILE_RETRY:-false}" | tr '[:upper:]' '[:lower:]')
    if [[ "$auto_tile_flag" =~ ^(1|true|yes|auto)$ ]]; then
        if [ -z "${PROXYZK_STAGE_USE_TILES:-}" ] || [[ "${PROXYZK_STAGE_USE_TILES:-}" =~ ^(0|false|no)$ ]]; then
            export PROXYZK_STAGE_USE_TILES=1
            export INFERENCE_STAGE_USE_TILES=true
            export PROXYZK_STAGE_TILE_ROW_CHUNK=${PROXYZK_STAGE_TILE_ROW_CHUNK:-32}
            export PROXYZK_STAGE_TILE_COL_CHUNK=${PROXYZK_STAGE_TILE_COL_CHUNK:-32}
            log_warn "[stage] 自动开启 tile 切分 (row_chunk=${PROXYZK_STAGE_TILE_ROW_CHUNK:-32}, col_chunk=${PROXYZK_STAGE_TILE_COL_CHUNK:-32}) 以满足 k=${target_k}"
        fi
    fi

    # 当固定 k 下仍触发 NotEnoughRows 时，进一步降低“每阶段合并层数”，优先把阶段切细以降低
    # boundary/cache/copy-link 带来的行数累加（特别是 ReLU + Pool 这种组合在 SimpleFloorPlanner 下
    # 容易因为多次 layout pass 叠加而爆行数）。
    local saved_stage_chunk="__unset__"
    if [ -n "${INFERENCE_STAGE_CHUNK+x}" ]; then
        saved_stage_chunk="$INFERENCE_STAGE_CHUNK"
    fi
    if [[ "$target_k" =~ ^[0-9]+$ ]] && [ "$target_k" -le 14 ]; then
        if [ -z "${INFERENCE_STAGE_CHUNK:-}" ] || [ "${INFERENCE_STAGE_CHUNK:-0}" -gt 1 ]; then
            export INFERENCE_STAGE_CHUNK=1
            log_warn "[stage] 固定 k=${target_k} 仍不足：临时设置 INFERENCE_STAGE_CHUNK=1 以强制更细粒度的 StageSpec"
        fi
    fi
    log_warn "[stage] 重建 StageSpec: ${stage_spec_path} (目标 k=$target_k)"
    local original_force="__unset__"
    if [ -n "${INFERENCE_STAGE_FORCE_REBUILD+x}" ]; then
        original_force="$INFERENCE_STAGE_FORCE_REBUILD"
    fi
    export INFERENCE_STAGE_FORCE_REBUILD="rebuild"
    rm -f "$stage_spec_path"
    if ! ensure_stage_spec_exists "$stage_spec_path" "$witness_path" "inference"; then
        if [ "$saved_stage_chunk" = "__unset__" ]; then
            unset INFERENCE_STAGE_CHUNK
        else
            export INFERENCE_STAGE_CHUNK="$saved_stage_chunk"
        fi
        if [ "$original_force" = "__unset__" ]; then
            unset INFERENCE_STAGE_FORCE_REBUILD
        else
            export INFERENCE_STAGE_FORCE_REBUILD="$original_force"
        fi
        return 1
    fi
    if [ "$original_force" = "__unset__" ]; then
        unset INFERENCE_STAGE_FORCE_REBUILD
    else
        export INFERENCE_STAGE_FORCE_REBUILD="$original_force"
    fi
    if [ "$saved_stage_chunk" = "__unset__" ]; then
        unset INFERENCE_STAGE_CHUNK
    else
        export INFERENCE_STAGE_CHUNK="$saved_stage_chunk"
    fi
    return 0
}

stage_k_for_index() {
    local idx="$1"
    if [ ${#INFERENCE_STAGE_K_VALUES[@]} -eq 0 ]; then
        return 1
    fi
    # 若只提供 1 个 k，则对所有阶段复用该 k
    if [ "${#INFERENCE_STAGE_K_VALUES[@]}" -eq 1 ]; then
        local candidate="${INFERENCE_STAGE_K_VALUES[0]}"
        if [[ "$candidate" =~ ^[0-9]+$ ]]; then
            printf '%s' "$candidate"
            return 0
        fi
    fi
    if [ "$idx" -lt "${#INFERENCE_STAGE_K_VALUES[@]}" ]; then
        local candidate="${INFERENCE_STAGE_K_VALUES[$idx]}"
        if [[ "$candidate" =~ ^[0-9]+$ ]]; then
            printf '%s' "$candidate"
            return 0
        fi
    fi
    return 1
}

should_use_stage_spec_multi() {
    local flag
    flag=$(echo "${INFERENCE_STAGE_SPEC_MULTI:-auto}" | tr '[:upper:]' '[:lower:]')
    if [[ "$flag" =~ ^(true|1|yes)$ ]]; then
        return 0
    fi
    if [[ "$flag" =~ ^(false|0|no)$ ]]; then
        return 1
    fi
    if [ ${#INFERENCE_STAGE_K_VALUES[@]} -gt 0 ]; then
        return 0
    fi
    return 1
}

should_use_python_inference_stage_spec() {
    local backend
    backend=$(echo "${INFERENCE_STAGE_SPEC_BACKEND:-auto}" | tr '[:upper:]' '[:lower:]')
    if [[ "$backend" =~ ^(python|py)$ ]]; then
        return 0
    fi
    if [[ "$backend" = "auto" ]]; then
        # 只要显式/默认设置了 INFERENCE_STAGE_CHUNK（例如默认=1），就优先走 Python 端 StageSpec 生成，
        # 以避免 Rust 端默认把多层合并成少量阶段导致 NotEnoughRowsAvailable。
        if [ -n "${INFERENCE_STAGE_CHUNK//[[:space:]]/}" ]; then
            return 0
        fi
        if [ -n "${INFERENCE_STAGE_MAX_K//[[:space:]]/}" ] || [ -n "${PROXYZK_STAGE_MAX_K//[[:space:]]/}" ] || [ -n "${INFERENCE_TARGET_STAGE_K//[[:space:]]/}" ] || [ -n "${INFERENCE_TARGET_K//[[:space:]]/}" ]; then
            return 0
        fi
    fi
    return 1
}

emit_inference_stage_spec_python() {
    local witness_path="$1"
    local spec_path="$2"
    local helper="${REPO_ROOT}/stage_spec_utils.py"
    if [ ! -f "$helper" ]; then
        log_warn "[stage] 找不到 stage_spec_utils.py，无法使用 Python StageSpec 生成器 ($helper)"
        return 1
    fi
    mkdir -p "$(dirname "$spec_path")"
    local stage_cmd=(python3 "$helper" emit --witness "$witness_path" --kind inference --output "$spec_path")
    if [ -n "$INFERENCE_STAGE_CHUNK" ]; then
        stage_cmd+=(--stage-chunk "$INFERENCE_STAGE_CHUNK")
    fi
    local ppl_flag
    ppl_flag=$(echo "${INFERENCE_PATCH_PER_LAYER:-false}" | tr '[:upper:]' '[:lower:]')
    if [[ "$ppl_flag" =~ ^(true|1|yes|auto)$ ]]; then
        stage_cmd+=(--patch-per-layer)
    fi
    # 默认不显式覆盖 stage-use-tiles：让 stage_spec_utils.py 走自身默认策略（默认开启 tile + auto 估算）。
    # 仅当 INFERENCE_STAGE_USE_TILES 被设置（含动态重试逻辑写入）时才传入覆盖值。
    if [ -n "${INFERENCE_STAGE_USE_TILES+x}" ]; then
        local tile_flag
        tile_flag=$(echo "${INFERENCE_STAGE_USE_TILES:-auto}" | tr '[:upper:]' '[:lower:]')
        if [[ ! "$tile_flag" =~ ^(true|false|auto)$ ]]; then
            tile_flag="auto"
        fi
        stage_cmd+=(--stage-use-tiles "$tile_flag")
    fi
    if "${stage_cmd[@]}" 2>&1 | tee -a "$LOG_FILE"; then
        log "[stage] Python StageSpec 生成完成: $spec_path"
        return 0
    fi
    log_error "[stage] Python StageSpec 生成失败: $spec_path"
    return 1
}

stage_spec_chunk_count() {
    local spec_path="$1"
    python3 - "$spec_path" <<'PY'
import json, sys
try:
    with open(sys.argv[1], 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    chunks = data.get("chunks") or []
    print(len(chunks))
except Exception:
    print(0)
PY
}

stage_spec_total_layers() {
    local spec_path="$1"
    python3 - "$spec_path" <<'PY'
import json, sys
try:
    with open(sys.argv[1], 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    total = data.get("total_layers")
    if isinstance(total, int) and total >= 0:
        print(total)
    else:
        print(0)
except Exception:
    print(0)
PY
}

extract_stage_spec_chunk() {
    local source_spec="$1"
    local target_stage="$2"
    local output_spec="$3"
    python3 - "$source_spec" "$target_stage" "$output_spec" <<'PY'
import json, sys
src, idx_raw, dst = sys.argv[1], sys.argv[2], sys.argv[3]
idx = int(idx_raw)
with open(src, 'r', encoding='utf-8') as fh:
    data = json.load(fh)
chunks = data.get("chunks") or []
selected = None
for pos, chunk in enumerate(chunks):
    stage = chunk.get("stage_index")
    if stage is None:
        stage = pos
    if stage == idx:
        selected = chunk
        break
if selected is None:
    if 0 <= idx < len(chunks):
        selected = chunks[idx]
    else:
        raise SystemExit(f"Stage index {idx} not found in {src}")
data["chunks"] = [selected]
with open(dst, 'w', encoding='utf-8') as fh:
    json.dump(data, fh, ensure_ascii=False, indent=2)
PY
}

stage_spec_chunk_is_tile() {
    local spec_path="$1"
    if [ ! -f "$spec_path" ]; then
        return 1
    fi
    python3 - "$spec_path" <<'PY'
import json, sys
path = sys.argv[1]
try:
    with open(path, 'r', encoding='utf-8') as fh:
        data = json.load(fh)
    chunks = data.get("chunks") or []
    if not chunks or not isinstance(chunks[0], dict):
        raise SystemExit(1)
    tile = chunks[0].get("tile")
    raise SystemExit(0 if tile is not None else 1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

auto_emit_training_stage_spec() {
    local witness_path="$1"
    local spec_path="$2"
    local helper="${REPO_ROOT}/stage_spec_utils.py"
    if [ ! -f "$helper" ]; then
        log_warn "[stage] 找不到 stage_spec_utils.py，无法自动生成训练 StageSpec ($helper)"
        return 1
    fi
    mkdir -p "$(dirname "$spec_path")"
    local tile_mode
    tile_mode=$(echo "${TRAINING_STAGE_USE_TILES:-auto}" | tr '[:upper:]' '[:lower:]')
    local stage_cmd=(python3 "$helper" emit --witness "$witness_path" --kind training --output "$spec_path")
    if [ -n "$TRAINING_STAGE_CHUNK" ]; then
        stage_cmd+=(--stage-chunk "$TRAINING_STAGE_CHUNK")
    fi
    if [[ "$tile_mode" =~ ^(true|false|auto)$ ]]; then
        stage_cmd+=(--stage-use-tiles "$tile_mode")
    fi
    if "${stage_cmd[@]}" 2>&1 | tee -a "$LOG_FILE"; then
        log "[stage] 已生成训练 StageSpec: $spec_path"
        return 0
    else
        log_error "[stage] 生成训练 StageSpec 失败: $spec_path"
        return 1
    fi
}

estimate_inference_stage_k() {
    local witness_path="$1"
    local spec_path="$2"
    python3 - "$witness_path" "$spec_path" <<'PY'
import json, math, os, sys

if len(sys.argv) < 3:
    raise SystemExit(1)
witness_path, spec_path = sys.argv[1:3]
with open(witness_path, 'r', encoding='utf-8') as f:
    witness = json.load(f)
layers = witness.get("layers") or []
layer_outputs = []
layer_shapes = []
layer_tiles = []
for layer in layers:
    base = layer.get("output") or layer.get("raw_output") or layer.get("input") or []
    layer_outputs.append(len(base))
    layer_shapes.append(layer.get("output_shape") or [])
    tile_map = {"by_id": {}, "by_index": {}, "by_range": {}}
    for tile in layer.get("tile_outputs") or []:
        tile_out = tile.get("output") or tile.get("raw_output") or []
        length = len(tile_out)
        tile_id = tile.get("tile_id")
        if tile_id:
            tile_map["by_id"][tile_id] = length
        idx = tile.get("tile_index")
        if idx is not None:
            tile_map["by_index"][idx] = length
        rr = tuple(tile.get("row_range") or [])
        cr = tuple(tile.get("col_range") or [])
        gr = tile.get("grid_row")
        gc = tile.get("grid_col")
        if rr or cr or gr is not None or gc is not None:
            tile_map["by_range"][(rr, cr, gr, gc)] = length
    layer_tiles.append(tile_map)

with open(spec_path, 'r', encoding='utf-8') as f:
    spec = json.load(f)

max_rows = 0
chunks = spec.get("chunks") or []
for chunk in chunks:
    ls = int(chunk.get("layer_start", 0))
    le = int(chunk.get("layer_end", 0))
    tile = chunk.get("tile")
    stage_rows = 0
    if tile and 0 <= ls < len(layer_outputs):
        tile_map = layer_tiles[ls]
        tile_len = None
        tid = tile.get("tile_id")
        if tid:
            tile_len = tile_map.get("by_id", {}).get(tid)
        if tile_len is None:
            idx = tile.get("tile_index")
            if idx is not None:
                tile_len = tile_map.get("by_index", {}).get(idx)
        if tile_len is None:
            key = (
                tuple(tile.get("row_range") or []),
                tuple(tile.get("col_range") or []),
                tile.get("grid_row"),
                tile.get("grid_col"),
            )
            tile_len = tile_map.get("by_range", {}).get(key)
        if tile_len is None:
            shape = layer_shapes[ls] if ls < len(layer_shapes) else []
            rr = tile.get("row_range") or []
            cr = tile.get("col_range") or []
            if len(shape) >= 4 and len(rr) >= 2 and len(cr) >= 2:
                batch = int(shape[0]) if shape[0] else 1
                channels = int(shape[1]) if shape[1] else 1
                rows = max(0, int(rr[1]) - int(rr[0]))
                cols = max(0, int(cr[1]) - int(cr[0]))
                tile_len = batch * channels * rows * cols
        if tile_len is None:
            tile_len = layer_outputs[ls]
        stage_rows = max(tile_len, 1)
    else:
        for idx in range(ls, le):
            if 0 <= idx < len(layer_outputs):
                stage_rows += layer_outputs[idx]
        if stage_rows == 0 and ls < len(layer_outputs):
            stage_rows = layer_outputs[ls]
    max_rows = max(max_rows, stage_rows)

if max_rows <= 0:
    raise SystemExit(1)

scale = float(os.environ.get("PROXYZK_STAGE_ROW_SCALE", "1.5"))
offset = float(os.environ.get("PROXYZK_STAGE_ROW_OVERHEAD", "4096"))
minimum = float(os.environ.get("PROXYZK_STAGE_ROW_MIN", "4096"))
estimated = max(max_rows * max(scale, 1.0) + offset, minimum)
k_value = int(math.ceil(math.log2(max(estimated, 1.0))))
print(f"{k_value}|{int(math.ceil(estimated))}|{max_rows}")
PY
}

auto_adjust_inference_k() {
    local witness_path="$1"
    local stage_spec_path="$2"
    if [ -z "$witness_path" ] || [ -z "$stage_spec_path" ]; then
        return
    fi
    if [ -n "$K_OVERRIDE" ] || [ "${K_WAS_USER_SET:-false}" = true ]; then
        return
    fi
    local flag
    flag=$(echo "${AUTO_SCALE_INFERENCE_K:-true}" | tr '[:upper:]' '[:lower:]')
    if [[ ! "$flag" =~ ^(1|true|yes|auto)$ ]]; then
        return
    fi
    if [ ! -f "$stage_spec_path" ] || [ ! -f "$witness_path" ]; then
        return
    fi
    local estimate
    if ! estimate=$(estimate_inference_stage_k "$witness_path" "$stage_spec_path" 2>/dev/null); then
        return
    fi
    local suggested_k estimated_rows raw_rows
    suggested_k=$(echo "$estimate" | cut -d'|' -f1)
    estimated_rows=$(echo "$estimate" | cut -d'|' -f2)
    raw_rows=$(echo "$estimate" | cut -d'|' -f3)
    if [[ ! "$suggested_k" =~ ^[0-9]+$ ]]; then
        return
    fi
    local max_auto_k="${MAX_AUTO_INFERENCE_K:-18}"
    local min_auto_k="${AUTO_INFERENCE_K_MIN:-0}"
    local allow_down_flag
    allow_down_flag=$(echo "${AUTO_INFERENCE_K_ALLOW_DOWNGRADE:-true}" | tr '[:upper:]' '[:lower:]')
    local allow_down=false
    if [[ "$allow_down_flag" =~ ^(1|true|yes|auto|down)$ ]]; then
        allow_down=true
    fi
    if [ "$suggested_k" -gt "$K" ]; then
        if dynamic_stage_split_enabled; then
            log_warn "[stage] 估计阶段需要更大的 k=$suggested_k，但已启用动态切分，尝试重新划分 StageSpec 而非提升 k"
            if apply_dynamic_stage_retry "$witness_path" "$stage_spec_path" "$K"; then
                auto_adjust_inference_k "$witness_path" "$stage_spec_path"
            else
                log_warn "[stage] StageSpec 动态切分失败，只能尝试提升 k"
                if [ "$suggested_k" -gt "$max_auto_k" ]; then
                    log_warn "[stage] 估计阶段行数需要 k=$suggested_k (>MAX_AUTO_INFERENCE_K=$max_auto_k)，请调整 StageSpec 或手动设置更大的 K_OVERRIDE"
                    return
                fi
                log_warn "[stage] 自动提升 k: $K -> $suggested_k (估计阶段行数≈$estimated_rows，原始输出≈${raw_rows:-?})"
                K="$suggested_k"
                update_params_file_for_k
                ensure_trusted_setup
            fi
            return
        fi
        if [ "$suggested_k" -gt "$max_auto_k" ]; then
            log_warn "[stage] 估计阶段行数需要 k=$suggested_k (>MAX_AUTO_INFERENCE_K=$max_auto_k)，请调整 StageSpec 或手动设置更大的 K_OVERRIDE"
            return
        fi
        log_warn "[stage] 自动提升 k: $K -> $suggested_k (估计阶段行数≈$estimated_rows，原始输出≈${raw_rows:-?})"
        K="$suggested_k"
        update_params_file_for_k
        ensure_trusted_setup
        return
    fi
    if [ "$allow_down" = true ] && [ "$suggested_k" -lt "$K" ]; then
        if [[ "$min_auto_k" =~ ^[0-9]+$ ]] && [ "$suggested_k" -lt "$min_auto_k" ]; then
            suggested_k="$min_auto_k"
        fi
        if [ "$suggested_k" -lt "$K" ]; then
            log "[stage] 自动降低 k: $K -> $suggested_k (估计阶段行数≈$estimated_rows，原始输出≈${raw_rows:-?})"
            K="$suggested_k"
            update_params_file_for_k
            ensure_trusted_setup
        fi
    fi
}

read_params_k() {
    local file="$1"
    python3 - "$file" <<'PY'
import sys
path = sys.argv[1]
try:
    with open(path, 'rb') as f:
        header = f.read(4)
    if len(header) != 4:
        raise ValueError('missing header bytes')
    print(int.from_bytes(header, 'little'))
except Exception:
    sys.exit(1)
PY
}

# 保证可信设置存在且匹配 K
run_trusted_setup() {
    log "正在生成可信设置 (k=$K)..."
    mkdir -p "$(dirname "$PARAMS_FILE")"
    set +e
    "$BIN" setup --k "$K" --output "$PARAMS_FILE" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    set -e
    if [ $status -ne 0 ]; then
        log_error "可信设置生成失败 (status=$status): $PARAMS_FILE"
        return $status
    fi

    PARAMS_META_K="$K"
    log "✅ 可信设置已写入: $PARAMS_FILE (params_k=$PARAMS_META_K)，后续任务将直接复用该二进制文件"
}

ensure_trusted_setup() {
    # K 可能在推理重试/阶段执行中动态变化；确保 params 路径与当前 K 对齐
    update_params_file_for_k
    if [ ! -f "$PARAMS_FILE" ]; then
        log_warn "未找到可信设置文件: $PARAMS_FILE"
        run_trusted_setup
        return
    fi

    local recorded_k
    recorded_k=$(read_params_k "$PARAMS_FILE")
    local status=$?
    if [ $status -ne 0 ]; then
        log_warn "无法读取可信设置文件或缺少k字段，重新生成: $PARAMS_FILE"
        run_trusted_setup
        return
    fi

    if [ "$recorded_k" != "$K" ]; then
        log_warn "可信设置文件中的k=$recorded_k 与期望的 k=$K 不一致，重新生成"
        run_trusted_setup
    else
        PARAMS_META_K="$recorded_k"
        log "📦 复用可信设置: $PARAMS_FILE (params_k=$PARAMS_META_K)"
    fi
}

# 继续下面的证明生成函数和操作命令...

generate_training_proof() {
    local client=$1
    local round=$2
    local proof_id="training_c${client}_r${round}"

    log "生成训练证明: Client=$client, Round=$round"
    local proof_start_ms=$(current_millis)

    local weights_old="${PROOF_DIR}/round_${round}_client_${client}_weights_old.json"
    local gradients="${PROOF_DIR}/round_${round}_client_${client}_gradients.json"
    local weights_new="${PROOF_DIR}/round_${round}_client_${client}_weights_new.json"
    local training_witness="${PROOF_DIR}/round_${round}_client_${client}_training_witness.json"
    local lookup_meta="${PROOF_DIR}/round_${round}_client_${client}_relu_table.json"

    if ! check_file_exists "$weights_old"; then return 1; fi
    if ! check_file_exists "$gradients"; then return 1; fi
    if ! check_file_exists "$weights_new"; then return 1; fi

    local output_proof="${OUTPUT_DIR}/training_client${client}_round${round}.proof"
    mkdir -p "$OUTPUT_DIR"

    log "  输入: $weights_old"
    log "  输入: $gradients"
    log "  输入: $weights_new"
    log "  输出: $output_proof"

    if ! check_binary; then
        return 1
    fi

    local -a cmd_env=()
    # 训练/阶段证明依赖 training_witness/quant_meta 的 scale；不要在脚本里强行覆盖 weight_scale。
    # 若你确实要覆盖（做 ablation），请显式设置 PROXYZK_WEIGHT_SCALE。
    if [ -n "${PROXYZK_WEIGHT_SCALE:-}" ]; then
        cmd_env+=("PROXYZK_WEIGHT_SCALE=$PROXYZK_WEIGHT_SCALE")
    fi
    # 关键：训练证明默认应以 quant_meta / training_witness 中的 scale 为准。
    # 仅当用户显式设置 PROXYZK_QUANT_SCALE 时才注入，避免默认值覆盖导致约束不匹配。
    if [ "${PROXYZK_QUANT_SCALE_USER_SET:-false}" = "true" ] && [ -n "${PROXYZK_QUANT_SCALE:-}" ]; then
        cmd_env+=("PROXYZK_QUANT_SCALE=$PROXYZK_QUANT_SCALE")
    fi

    set +e
    local cmd=(
        "$BIN" train
        --params "$PARAMS_FILE"
        --weights-old "$weights_old"
        --gradients "$gradients"
        --weights-new "$weights_new"
        --output "$output_proof"
        --client "$client"
        --round "$round"
    )
        local training_use_witness
        training_use_witness="$(echo "${TRAINING_USE_WITNESS:-true}" | tr '[:upper:]' '[:lower:]')"
        if [[ "$training_use_witness" =~ ^(0|false|no|off)$ ]]; then
            log_warn "[train] TRAINING_USE_WITNESS=${training_use_witness}，仅使用 weights/gradients 基础路径（不附加 training_witness）"
        elif [ -f "$training_witness" ]; then
            log "  见证: $training_witness"
            cmd+=(--training-witness "$training_witness")
            if [ -f "$lookup_meta" ]; then
                cmd+=(--lookup-meta "$lookup_meta")
            fi
            if should_use_training_stage_spec; then
                local stage_spec_hint
                if [ -n "$TRAINING_STAGE_SPEC_PATH" ]; then
                    stage_spec_hint="$TRAINING_STAGE_SPEC_PATH"
                else
                    stage_spec_hint="${training_witness%.json}_stage_spec.json"
                fi
                local stage_spec_path="$stage_spec_hint"
                if [ ! -f "$stage_spec_path" ]; then
                    local emit_flag
                    emit_flag=$(echo "${TRAINING_STAGE_SPEC_AUTO_EMIT:-true}" | tr '[:upper:]' '[:lower:]')
                    if [[ "$emit_flag" =~ ^(1|true|yes|auto)$ ]]; then
                        auto_emit_training_stage_spec "$training_witness" "$stage_spec_path" || true
                    fi
                fi
                if [ -f "$stage_spec_path" ]; then
                    log "  StageSpec: $stage_spec_path"
                    cmd+=(--stage-spec "$stage_spec_path")
                else
                    log_warn "[stage] 未找到训练 StageSpec，退回单阶段 (hint=${stage_spec_hint})"
                fi
            fi
        elif [ -f "$lookup_meta" ]; then
            cmd+=(--lookup-meta "$lookup_meta")
        fi

        local cmd_label="ProxyZK train (client=$client, round=$round)"
        local cmd_start_epoch_ms=$(current_millis)
        log "🕒  ${cmd_label} 开始: $(date '+%Y-%m-%d %H:%M:%S')"
        log_debug "执行训练命令: ${cmd[*]}"
        env "${cmd_env[@]}" "${cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
        local status=${PIPESTATUS[0]}
        local cmd_end_epoch_ms=$(current_millis)
        local cmd_elapsed_ms=$((cmd_end_epoch_ms - cmd_start_epoch_ms))
        log "🕒  ${cmd_label} 结束: $(date '+%Y-%m-%d %H:%M:%S') (status=$status, 耗时: $(format_duration_ms $cmd_elapsed_ms))"
        set -e

        if [ $status -ne 0 ]; then
            log_error "ProxyZK train 执行失败 (client=$client, round=$round)"
            return $status
        fi

    if [ ! -f "$output_proof" ]; then
        log_error "未找到输出证明文件: $output_proof"
        return 1
    fi

    local proof_end_ms=$(current_millis)
    local proof_duration_ms=$((proof_end_ms - proof_start_ms))
    PROOF_TIMES[$proof_id]=$proof_duration_ms

    local proof_size_bytes
    if proof_size_bytes=$(record_proof_size "training" "$proof_id" "$output_proof"); then
        log "📦 训练证明大小: $(format_bytes $proof_size_bytes)"
    fi

    log "✅ 训练证明已生成 (耗时: $(format_duration_ms $proof_duration_ms)): $output_proof"
}


generate_inference_proof() {
    local client=$1
    local round=$2
    local proof_id="inference_c${client}_r${round}"
    local proof_system_lower
    proof_system_lower="$(echo "${PROOF_SYSTEM:-}" | tr '[:upper:]' '[:lower:]')"

    if ! is_subcommand_available "inference"; then
        log_warn "ProxyZK 当前版本未提供 inference 子命令，已跳过 Client=$client, Round=$round"
        return 2
    fi

    local witness="${PROOF_DIR}/inference_client${client}_round${round}.json"
    local output_proof="${OUTPUT_DIR}/inference_client${client}_round${round}.proof"

    # P0：推理量化/权重缩放优先跟随 witness（除非用户显式指定），避免“witness 用一套 scale，prove 用另一套”导致 proof verify 失败。
    local effective_quant_scale="${PROXYZK_QUANT_SCALE:-}"
    local effective_weight_scale="${PROXYZK_WEIGHT_SCALE:-}"
    if [ "$PROXYZK_QUANT_SCALE_USER_SET" = "false" ] || [ -z "$effective_quant_scale" ] || [ "$PROXYZK_WEIGHT_SCALE_USER_SET" = "false" ] || [ -z "$effective_weight_scale" ]; then
        local inferred
        inferred="$(infer_scales_from_inference_witness "$witness" || true)"
        if [ "$PROXYZK_QUANT_SCALE_USER_SET" = "false" ] || [ -z "$effective_quant_scale" ]; then
            if [[ "$inferred" == *"quant_scale="* ]]; then
                effective_quant_scale="$(echo "$inferred" | sed -n 's/.*quant_scale=\([0-9][0-9]*\).*/\1/p')"
            fi
        fi
        if [ "$PROXYZK_WEIGHT_SCALE_USER_SET" = "false" ] || [ -z "$effective_weight_scale" ]; then
            if [[ "$inferred" == *"weight_scale="* ]]; then
                effective_weight_scale="$(echo "$inferred" | sed -n 's/.*weight_scale=\([0-9][0-9]*\).*/\1/p')"
            fi
        fi
    fi
    if [ -z "$effective_quant_scale" ]; then
        effective_quant_scale=256
    fi
    if [ -z "$effective_weight_scale" ]; then
        effective_weight_scale=1024
    fi

    local model_file="${PROOF_DIR}/model_client${client}_round${round}.onnx"
    if [ ! -f "$model_file" ]; then
        for candidate in \
            "${PROOF_DIR}/model_client${client}_round0.onnx" \
            "${PROOF_DIR}/model_round${round}.onnx" \
            "${PROOF_DIR}/model.onnx"; do
            if [ -f "$candidate" ]; then
                model_file="$candidate"
                log_debug "使用ONNX模型: $model_file"
                break
            fi
        done
    fi

    if [ ! -f "$model_file" ]; then
        log_error "找不到ONNX模型文件: $model_file"
        log_error "请先运行训练生成ONNX模型"
        return 1
    fi

    if ! check_file_exists "$witness"; then return 1; fi

    # P1：推理默认启用 UnifiedLayout（减少 advice 列数量，降低证明时间/内存）；若需回退旧布局可显式设置 PROXYZK_UNIFIED_LAYOUT=0。
    if [ -z "${PROXYZK_UNIFIED_LAYOUT+x}" ]; then
        export PROXYZK_UNIFIED_LAYOUT=1
    fi

    local dynamic_enabled=false
    local dynamic_base_k=""
    local dynamic_retry_count=0
    local dynamic_retry_limit="${INFERENCE_DYNAMIC_STAGE_MAX_RETRY:-3}"
    local saved_inference_stage_max="__unset__"
    local saved_proxy_stage_max="__unset__"

    if dynamic_stage_split_enabled; then
        dynamic_enabled=true
        if ! dynamic_base_k=$(get_dynamic_stage_target_k); then
            dynamic_base_k="$K"
        fi
        if [ -n "${INFERENCE_STAGE_MAX_K+x}" ]; then
            saved_inference_stage_max="$INFERENCE_STAGE_MAX_K"
        fi
        if [ -n "${PROXYZK_STAGE_MAX_K+x}" ]; then
            saved_proxy_stage_max="$PROXYZK_STAGE_MAX_K"
        fi
        if [ -z "${INFERENCE_STAGE_MAX_K:-}" ]; then
            export INFERENCE_STAGE_MAX_K="$dynamic_base_k"
        fi
        if [ -z "${PROXYZK_STAGE_MAX_K:-}" ]; then
            export PROXYZK_STAGE_MAX_K="$dynamic_base_k"
        fi
    fi

    mkdir -p "$OUTPUT_DIR"
    local attempt=0
    local inference_via_stage_sequence=false
    local inference_status=1
    # 防止失败时复用旧的“最终输出”
    rm -f "$output_proof"
    while true; do
        attempt=$((attempt + 1))
        LAST_INFERENCE_NEEDS_RESPLIT=false
        maybe_enable_dynamic_stage_split "$witness"

        local stage_cli_args=()
        local stage_patch_set=false
        local stage_spec_set=false
        local active_stage_spec=""

        local explicit_stage_spec_raw="${INFERENCE_STAGE_SPEC_PATH:-${USE_EXISTING_STAGE_SPEC:-}}"
        local explicit_stage_spec=""
        if [ -n "$explicit_stage_spec_raw" ]; then
            if ! explicit_stage_spec=$(abs_path_safe "$explicit_stage_spec_raw"); then
                explicit_stage_spec="$explicit_stage_spec_raw"
            fi
        fi
    if [ -n "$explicit_stage_spec" ]; then
        if ! ensure_stage_spec_exists "$explicit_stage_spec" "$witness"; then
            return 1
        fi
        stage_cli_args+=(--stage-spec "$explicit_stage_spec")
        stage_spec_set=true
        active_stage_spec="$explicit_stage_spec"
        log "[stage] 使用自定义 StageSpec: $explicit_stage_spec"
    else
        local inferred_stage_spec="${witness%.json}_stage_spec.json"
        if [ -n "$inferred_stage_spec" ]; then
            if ! inferred_stage_spec=$(abs_path_safe "$inferred_stage_spec"); then
                inferred_stage_spec="${witness%.json}_stage_spec.json"
            fi
        fi
        if [ -f "$inferred_stage_spec" ]; then
            if ! ensure_stage_spec_exists "$inferred_stage_spec" "$witness"; then
                return 1
            fi
            stage_cli_args+=(--stage-spec "$inferred_stage_spec")
            stage_spec_set=true
            active_stage_spec="$inferred_stage_spec"
            log_debug "[stage] 自动附加 StageSpec: $inferred_stage_spec"
        else
                if ensure_stage_spec_exists "$inferred_stage_spec" "$witness"; then
                    stage_cli_args+=(--stage-spec "$inferred_stage_spec")
                    stage_spec_set=true
                    log "[stage] 自动生成 StageSpec: $inferred_stage_spec"
                    active_stage_spec="$inferred_stage_spec"
                fi
            fi
        fi

        if [ -n "$active_stage_spec" ]; then
            auto_adjust_inference_k "$witness" "$active_stage_spec"
        fi

        if [ "$stage_spec_set" = false ]; then
            if [ -n "${INFERENCE_STAGE_PATCH_INDEX:-}" ]; then
                stage_cli_args+=(--patch-index "$INFERENCE_STAGE_PATCH_INDEX")
                stage_patch_set=true
            else
                local auto_patch_flag
                auto_patch_flag=$(echo "${INFERENCE_AUTO_PATCH_INDEX:-false}" | tr '[:upper:]' '[:lower:]')
                if [[ "$auto_patch_flag" =~ ^(1|true|yes|on|auto)$ ]]; then
                    local witness_dir
                    witness_dir="$(dirname "$witness")"
                    local inferred_patch_index="${witness_dir}/patch_index_client${client}_round${round}.json"
                    if [ -f "$inferred_patch_index" ]; then
                        stage_cli_args+=(--patch-index "$inferred_patch_index")
                        stage_patch_set=true
                        log_warn "[stage] 自动附加 PatchIndex（可能显著增大 stage 数；可设置 INFERENCE_AUTO_PATCH_INDEX=0 关闭）: $inferred_patch_index"
                    fi
                fi
            fi
        fi

        local stage_chunk_effective="${INFERENCE_STAGE_CHUNK:-}"
        if [ -z "$stage_chunk_effective" ] && [ "$stage_patch_set" = false ] && [ "$stage_spec_set" = false ]; then
            local safe_flag
            safe_flag=$(echo "${INFERENCE_AUTO_SAFE_CHUNK:-true}" | tr '[:upper:]' '[:lower:]')
            if [[ "$safe_flag" =~ ^(1|true|yes|auto|safe)$ ]]; then
                local safe_chunk="${INFERENCE_SAFE_CHUNK_SIZE:-4}"
                if [[ "$safe_chunk" =~ ^[0-9]+$ ]] && [ "$safe_chunk" -gt 0 ]; then
                    stage_chunk_effective="$safe_chunk"
                    log_warn "[stage] 未显式提供 StageSpec/patch_index，自动设置 --stage-chunk=${stage_chunk_effective} (INFERENCE_SAFE_CHUNK_SIZE)"
                fi
            fi
        fi

        if [ -n "$stage_chunk_effective" ]; then
            stage_cli_args+=(--stage-chunk "$stage_chunk_effective")
        fi

        local patch_per_layer_flag
        patch_per_layer_flag=$(echo "${INFERENCE_PATCH_PER_LAYER:-false}" | tr '[:upper:]' '[:lower:]')
        if [ "$stage_spec_set" = false ] && [[ "$patch_per_layer_flag" =~ ^(true|1|yes|auto)$ ]]; then
            stage_cli_args+=(--patch-per-layer)
        fi

        log "生成推理证明: Client=$client, Round=$round (attempt=${attempt})"
        log "  见证: $witness"
        log "  模型: $model_file"
        log "  输出: $output_proof"

        if ! check_binary; then return 1; fi

        inference_status=0
        inference_via_stage_sequence=false
        # 默认优先让 Rust 端一次性执行 staged inference（stage_spec.len()>1），它会在同一进程内做阶段链接/校验；
        # 仅当用户显式提供每阶段 k（INFERENCE_STAGE_K_LIST）或强制分段执行时，才用脚本逐段调用。
        local run_stage_sequence=false
        local force_seq_flag
        force_seq_flag=$(echo "${INFERENCE_STAGE_RUN_SEPARATE:-false}" | tr '[:upper:]' '[:lower:]')
        if [ ${#INFERENCE_STAGE_K_VALUES[@]} -gt 0 ]; then
            run_stage_sequence=true
        elif [[ "$force_seq_flag" =~ ^(1|true|yes|separate)$ ]]; then
            run_stage_sequence=true
        fi

        if [ "$stage_spec_set" = true ] && should_use_stage_spec_multi && [ "$run_stage_sequence" = true ]; then
            local chunk_total
            chunk_total=$(stage_spec_chunk_count "$active_stage_spec")
            if [ -z "$chunk_total" ] || [ "$chunk_total" -le 0 ]; then
                log_error "StageSpec ${active_stage_spec} 不含有效阶段"
                inference_status=1
            else
                if PROXYZK_QUANT_SCALE="$effective_quant_scale" \
                    PROXYZK_WEIGHT_SCALE="$effective_weight_scale" \
                    run_inference_stage_sequence "$client" "$round" "$witness" "$model_file" "$output_proof" "$chunk_total" "$active_stage_spec" "stage-spec"; then
                    inference_status=0
                    inference_via_stage_sequence=true
                else
                    inference_status=$?
                fi
            fi
        else
            PROXYZK_QUANT_SCALE="$effective_quant_scale" \
                PROXYZK_WEIGHT_SCALE="$effective_weight_scale" \
                proxyzk_inference_once "$client" "$round" "$witness" "$model_file" "$output_proof" "${stage_cli_args[@]}"
            inference_status=$?
        fi

        if [ $inference_status -eq 0 ]; then
            break
        fi

        local needs_resplit=false
        if [ "$dynamic_enabled" = true ] && [ -n "$active_stage_spec" ]; then
            if [ "${LAST_INFERENCE_NEEDS_RESPLIT:-false}" = true ] || [ $inference_status -eq 200 ]; then
                needs_resplit=true
            fi
        fi

        if [ "$needs_resplit" = true ]; then
            if [ "$dynamic_retry_count" -ge "$dynamic_retry_limit" ]; then
                log_error "[stage] 动态切分已重试 ${dynamic_retry_limit} 次仍无法满足 k 限制"
                inference_status=1
                break
            fi
            dynamic_retry_count=$((dynamic_retry_count + 1))
            local effective_k="$dynamic_base_k"
            if [[ "$effective_k" =~ ^[0-9]+$ ]]; then
                effective_k=$((effective_k - dynamic_retry_count))
                if [ "$effective_k" -lt 8 ]; then
                    effective_k=8
                fi
            else
                effective_k="$K"
            fi
            log_warn "[stage] 重新划分阶段以满足 k=${effective_k}，重试 #${dynamic_retry_count}"
            if ! apply_dynamic_stage_retry "$witness" "$active_stage_spec" "$effective_k"; then
                log_error "[stage] StageSpec 重建失败，无法继续"
                inference_status=1
                break
            fi
            continue
        fi

        log_error "ProxyZK inference 执行失败 (client=$client, round=$round)"
        return 1
    done

    if [ "$dynamic_enabled" = true ]; then
        if [ "$saved_inference_stage_max" = "__unset__" ]; then
            unset INFERENCE_STAGE_MAX_K
        else
            export INFERENCE_STAGE_MAX_K="$saved_inference_stage_max"
        fi
        if [ "$saved_proxy_stage_max" = "__unset__" ]; then
            unset PROXYZK_STAGE_MAX_K
        else
            export PROXYZK_STAGE_MAX_K="$saved_proxy_stage_max"
        fi
    fi

    if [ "${inference_status:-1}" -ne 0 ]; then
        return 1
    fi

    if [ "$inference_via_stage_sequence" = true ]; then
        return 0
    fi

    PROOF_TIMES[$proof_id]=$LAST_INFERENCE_ELAPSED_MS

    local proof_size_bytes
    if proof_size_bytes=$(record_proof_size "inference" "$proof_id" "$output_proof"); then
        log "📦 推理证明大小: $(format_bytes $proof_size_bytes)"
    fi
    post_inference_stage_report "$output_proof" "$proof_system_lower"
    return $?
}

generate_dp_proof() {
    local client=$1
    local round=$2
    local proof_id="dp_c${client}_r${round}"

    if [[ "${DISABLE_DP,,}" == "true" ]]; then
        log_warn "DP证明已禁用，跳过 Client=$client, Round=$round"
        return 2
    fi

    local witness="${PROOF_DIR}/dp_client${client}_round${round}.json"
    local output_proof="${OUTPUT_DIR}/dp_client${client}_round${round}.proof"

    if ! check_file_exists "$witness"; then return 1; fi

    log "生成DP证明: Client=$client, Round=$round"
    log "  见证: $witness"
    log "  输出: $output_proof"

    if ! check_binary; then return 1; fi
    local -a cmd_env=()
    if [ "$PROXYZK_WEIGHT_SCALE_USER_SET" = "false" ]; then
        cmd_env+=("PROXYZK_WEIGHT_SCALE=10000")
    elif [ -n "${PROXYZK_WEIGHT_SCALE:-}" ]; then
        cmd_env+=("PROXYZK_WEIGHT_SCALE=$PROXYZK_WEIGHT_SCALE")
    fi
    if [ -n "${PROXYZK_QUANT_SCALE:-}" ]; then
        cmd_env+=("PROXYZK_QUANT_SCALE=$PROXYZK_QUANT_SCALE")
    fi

    set +e
    local dp_cmd=(
        "$BIN" dp
        --params "$PARAMS_FILE"
        --k "$K"
        --witness "$witness"
        --output "$output_proof"
        --client "$client"
        --round "$round"
    )

    local privacy_params_default="${PROOF_DIR}/privacy_params_full.json"
    if [ -f "$privacy_params_default" ]; then
        dp_cmd+=(--privacy-params "$privacy_params_default")
    fi

    local trace_candidate="${PROOF_DIR}/privacy_trace_full.json"
    if [ -f "$trace_candidate" ]; then
        dp_cmd+=(--privacy-trace "$trace_candidate")
    fi

    local cmd_label="ProxyZK dp (client=$client, round=$round)"
    local cmd_start_epoch_ms=$(current_millis)
    log "🕒  ${cmd_label} 开始: $(date '+%Y-%m-%d %H:%M:%S')"
    env "${cmd_env[@]}" "${dp_cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    local cmd_end_epoch_ms=$(current_millis)
    local cmd_elapsed_ms=$((cmd_end_epoch_ms - cmd_start_epoch_ms))
    log "🕒  ${cmd_label} 结束: $(date '+%Y-%m-%d %H:%M:%S') (status=$status, 耗时: $(format_duration_ms $cmd_elapsed_ms))"
    set -e

    if [ $status -ne 0 ]; then
        log_error "ProxyZK dp 执行失败 (client=$client, round=$round)"
        return $status
    fi

    PROOF_TIMES[$proof_id]=$cmd_elapsed_ms

    local proof_size_bytes
    if proof_size_bytes=$(record_proof_size "dp" "$proof_id" "$output_proof"); then
        log "📦 DP证明大小: $(format_bytes $proof_size_bytes)"
    fi
    return 0
}

generate_mutual_proof() {
    local client=$1
    local round=$2
    local proof_id="mutual_c${client}_r${round}"

    if ! is_subcommand_available "mutual"; then
        log_warn "ProxyZK 当前版本未提供 mutual 子命令，已跳过 Client=$client, Round=$round"
        return 2
    fi

    local witness="${PROOF_DIR}/mutual_client${client}_round${round}.json"
    local output_proof="${OUTPUT_DIR}/mutual_client${client}_round${round}.proof"
    local training_witness="${PROOF_DIR}/round_${round}_client_${client}_training_witness.json"
    local lookup_meta="${PROOF_DIR}/round_${round}_client_${client}_relu_table.json"
    local quant_meta="${PROOF_DIR}/round_${round}_client_${client}_quant_meta.json"

    if ! check_file_exists "$witness"; then return 1; fi

    log "生成互学习证明: Client=$client, Round=$round"
    log "  见证: $witness"
    log "  输出: $output_proof"

    if ! check_binary; then return 1; fi

    local cmd_label="ProxyZK mutual (client=$client, round=$round)"
    local cmd_start_epoch_ms=$(current_millis)
    log "🕒  ${cmd_label} 开始: $(date '+%Y-%m-%d %H:%M:%S')"
    set +e
    local -a cmd_env=()
    if [ "$PROXYZK_WEIGHT_SCALE_USER_SET" = "false" ]; then
        cmd_env+=("PROXYZK_WEIGHT_SCALE=10000")
    elif [ -n "${PROXYZK_WEIGHT_SCALE:-}" ]; then
        cmd_env+=("PROXYZK_WEIGHT_SCALE=$PROXYZK_WEIGHT_SCALE")
    fi
    if [ -n "${PROXYZK_QUANT_SCALE:-}" ]; then
        cmd_env+=("PROXYZK_QUANT_SCALE=$PROXYZK_QUANT_SCALE")
    fi

    local prefer_enhanced=false
    local require_enhanced=false
    local fallback_basic=false
    if [[ "$(echo "${MUTUAL_PREFER_ENHANCED}" | tr '[:upper:]' '[:lower:]')" =~ ^(1|true|yes|on)$ ]]; then
        prefer_enhanced=true
    fi
    if [[ "$(echo "${MUTUAL_REQUIRE_ENHANCED}" | tr '[:upper:]' '[:lower:]')" =~ ^(1|true|yes|on)$ ]]; then
        require_enhanced=true
    fi
    if [[ "$(echo "${MUTUAL_FALLBACK_BASIC}" | tr '[:upper:]' '[:lower:]')" =~ ^(1|true|yes|on)$ ]]; then
        fallback_basic=true
    fi
    if [[ "${FORCE_ENHANCED,,}" == "true" ]]; then
        require_enhanced=true
    fi

    local -a cmd=(
        "$BIN" mutual
        --params "$PARAMS_FILE"
        --k "$K"
        --witness "$witness"
        --output "$output_proof"
        --client "$client"
        --round "$round"
    )
    local attempted_enhanced=false
    if [ "$prefer_enhanced" = true ]; then
        if [ -f "$training_witness" ]; then
            attempted_enhanced=true
            log "  mutual_enhanced: 使用 training_witness=$training_witness"
            cmd+=(--training-witness "$training_witness")
            if [ -f "$lookup_meta" ]; then
                cmd+=(--lookup-meta "$lookup_meta")
            fi
            if [ -f "$quant_meta" ]; then
                cmd+=(--quant-meta "$quant_meta")
            fi
        else
            if [ "$require_enhanced" = true ]; then
                log_error "[mutual] 需要 mutual_enhanced，但缺少 training_witness: $training_witness"
                return 1
            fi
            log_warn "[mutual] 未找到 training_witness，退回 mutual_basic: $training_witness"
        fi
    elif [ "$require_enhanced" = true ]; then
        log_error "[mutual] MUTUAL_REQUIRE_ENHANCED=1 但 MUTUAL_PREFER_ENHANCED=0；请设置 MUTUAL_PREFER_ENHANCED=1"
        return 1
    fi

    env "${cmd_env[@]}" "${cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    if [ $status -ne 0 ] && [ "$attempted_enhanced" = true ] && [ "$fallback_basic" = true ]; then
        log_warn "[mutual] mutual_enhanced 失败，尝试回退 mutual_basic（可通过 MUTUAL_FALLBACK_BASIC=0 关闭）"
        cmd=(
            "$BIN" mutual
            --params "$PARAMS_FILE"
            --k "$K"
            --witness "$witness"
            --output "$output_proof"
            --client "$client"
            --round "$round"
        )
        env "${cmd_env[@]}" "${cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
        status=${PIPESTATUS[0]}
    fi
    local cmd_end_epoch_ms=$(current_millis)
    local cmd_elapsed_ms=$((cmd_end_epoch_ms - cmd_start_epoch_ms))
    log "🕒  ${cmd_label} 结束: $(date '+%Y-%m-%d %H:%M:%S') (status=$status, 耗时: $(format_duration_ms $cmd_elapsed_ms))"
    set -e

    if [ $status -ne 0 ]; then
        log_error "ProxyZK mutual 执行失败 (client=$client, round=$round)"
        return $status
    fi

    PROOF_TIMES[$proof_id]=$cmd_elapsed_ms

    local proof_size_bytes
    if proof_size_bytes=$(record_proof_size "mutual" "$proof_id" "$output_proof"); then
        log "📦 互学习证明大小: $(format_bytes $proof_size_bytes)"
    fi
    return 0
}


generate_proofs() {
    log "开始批量生成证明..."
    log "证明类型: $PROOF_TYPE"
    log "客户端区间: $CLIENT_START ~ $((CLIENT_START + N_CLIENTS - 1))"
    log "轮次区间: $ROUND_START ~ $((ROUND_START + N_ROUNDS - 1))"
    log "输入目录: $PROOF_DIR"
    log "输出目录: $OUTPUT_DIR"

    case "$PROOF_TYPE" in
        training|all|inference|dp|mutual)
            ;;
        *)
            log_error "当前脚本暂不支持证明类型: $PROOF_TYPE"
            return 1
            ;;
    esac

    maybe_auto_compile
    start_timer "证明生成"

    local training_jobs_handled=false
    local skip_nested_loops=false
    local autodetect_flag="$(echo "${AUTO_DETECT_TRAINING_INPUTS:-true}" | tr '[:upper:]' '[:lower:]')"

    if [[ "$PROOF_TYPE" == "training" || "$PROOF_TYPE" == "all" ]]; then
        if [[ "$autodetect_flag" =~ ^(true|1|yes)$ ]]; then
            if discover_training_inputs; then
                log "🔍 自动检测到 ${#TRAINING_JOBS[@]} 组训练输入，将按实际文件范围生成训练证明"
            elif [ "$PROOF_TYPE" = "training" ]; then
                log_error "未找到任何 round_*_client_*_weights_old.json 输入文件，无法生成训练证明"
                log "提示: 请先运行 trainer.py 或相关训练脚本导出 proof/round_* 文件，再执行此命令。"
                return 1
            fi
        fi
        auto_adjust_training_k
    fi

    ensure_trusted_setup
    run_dp_fixture_test

    if [ ! -d "$PROOF_DIR" ]; then
        log_error "输入目录不存在: $PROOF_DIR"
        log "提示: 请先运行Python训练脚本生成证明输入文件"
        return 1
    fi

    mkdir -p "$OUTPUT_DIR"

    maybe_repair_inference_witness_dir

    local total_proofs=0
    local success_proofs=0
    local skipped_proofs=0

    if [ "$PROOF_TYPE" = "training" ] && [ "$USE_TRAINING_DISCOVERY" = "true" ]; then
        run_training_jobs_from_list
        skip_nested_loops=true
    elif [ "$PROOF_TYPE" = "all" ] && [ "$USE_TRAINING_DISCOVERY" = "true" ]; then
        run_training_jobs_from_list
        training_jobs_handled=true
    fi

    if [ "$skip_nested_loops" != "true" ]; then
        for ((client=CLIENT_START; client<CLIENT_START+N_CLIENTS; client++)); do
            for ((round=ROUND_START; round<ROUND_START+N_ROUNDS; round++)); do
                log ""
                log "--- Client $client, Round $round ---"

                case "$PROOF_TYPE" in
                    training)
                        run_proof_with_stats generate_training_proof $client $round
                        ;;
                    inference)
                        run_proof_with_stats generate_inference_proof $client $round
                        ;;
                    dp)
                        run_proof_with_stats generate_dp_proof $client $round
                        ;;
                    mutual)
                        run_proof_with_stats generate_mutual_proof $client $round
                        ;;
                    all)
                        if [ "$training_jobs_handled" != "true" ]; then
                            run_proof_with_stats generate_training_proof $client $round
                        fi
                        run_proof_with_stats generate_inference_proof $client $round
                        run_proof_with_stats generate_dp_proof $client $round
                        run_proof_with_stats generate_mutual_proof $client $round
                        ;;
                    *)
                        log_error "未知证明类型: $PROOF_TYPE"
                        return 1
                        ;;
                esac
            done
        done
    fi

    end_timer "证明生成"

    log ""
    log "========================================="
    log "证明生成完成"
    log "总计尝试: $total_proofs"
    log "成功生成: $success_proofs"
    log "跳过数量: $skipped_proofs"
    log "失败数量: $((total_proofs - success_proofs - skipped_proofs))"
    log "输出目录: $OUTPUT_DIR"
    log "========================================="
}

aggregate_proofs() {
    log "🌳 开始递归默克尔树聚合..."
    start_timer "递归聚合"

    ensure_trusted_setup

    if [ ! -d "$OUTPUT_DIR" ]; then
        log_error "输出目录不存在: $OUTPUT_DIR"
        return 1
    fi

    mapfile -t proof_files < <(find "$OUTPUT_DIR" -maxdepth 1 -name "$AGGREGATION_PATTERN" -type f | sort)
    if [ "${#proof_files[@]}" -lt 2 ]; then
        log_warn "可聚合证明少于2个，跳过"
        return 0
    fi

    if ! check_binary; then
        log_error "ProxyZK二进制文件不存在"
        return 1
    fi

    log "输入目录: $OUTPUT_DIR"
    log "匹配模式: $AGGREGATION_PATTERN"
    log "证明数量: ${#proof_files[@]}"

    local aggregated_output="${OUTPUT_DIR}/aggregated_proof.json"

    local aggregation_mode
    if ! aggregation_mode="$(select_aggregation_mode "${proof_files[@]}")"; then
        return 1
    fi

    log_debug "调用ProxyZK执行递归聚合..."
    set +e
    local cmd=("$BIN" aggregate --params "$PARAMS_FILE" --k "$K" --output "$aggregated_output")
    if [ "$aggregation_mode" = "full" ]; then
        cmd+=(--full-recursive)
    fi
    for proof_file in "${proof_files[@]}"; do
        cmd+=(--proof "$proof_file")
    done
    local cmd_label="ProxyZK aggregate"
    if [ "$aggregation_mode" = "full" ]; then
        cmd_label="ProxyZK aggregate --full-recursive"
        log "🔁 聚合模式: full-recursive (snark-in-snark)"
    else
        log "🔁 聚合模式: hash-tree (兼容模式)"
    fi
    local cmd_start_epoch_ms=$(current_millis)
    log "🕒  ${cmd_label} 开始: $(date '+%Y-%m-%d %H:%M:%S')"
    "${cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    local cmd_end_epoch_ms=$(current_millis)
    local cmd_elapsed_ms=$((cmd_end_epoch_ms - cmd_start_epoch_ms))
    log "🕒  ${cmd_label} 结束: $(date '+%Y-%m-%d %H:%M:%S') (status=$status, 耗时: $(format_duration_ms $cmd_elapsed_ms))"
    set -e

    if [ $status -eq 0 ]; then
        end_timer "递归聚合"
        log ""
        log "✅ 递归聚合完成: $aggregated_output"
    else
        log_error "递归聚合失败"
        return 1
    fi
}

# 🌳 新增：演示递归聚合
demo_aggregation() {
    log "🌳 演示递归默克尔树聚合..."
    start_timer "演示聚合"

    if ! check_binary; then
        return 1
    fi

    mapfile -t proof_files < <(find "$OUTPUT_DIR" -maxdepth 1 -name "$AGGREGATION_PATTERN" -type f | sort)
    if [ "${#proof_files[@]}" -lt 2 ]; then
        log_warn "演示聚合需要至少两个证明，当前找到 ${#proof_files[@]} 个"
        return 0
    fi

    local aggregated_output="${OUTPUT_DIR}/aggregated_demo.json"
    log "使用证明:${proof_files[*]}"

    local aggregation_mode
    if ! aggregation_mode="$(select_aggregation_mode "${proof_files[@]}")"; then
        return 1
    fi

    set +e
    local cmd=("$BIN" aggregate --params "$PARAMS_FILE" --k "$K" --output "$aggregated_output")
    if [ "$aggregation_mode" = "full" ]; then
        cmd+=(--full-recursive)
        log "🔁 演示聚合模式: full-recursive (snark-in-snark)"
    else
        log "🔁 演示聚合模式: hash-tree (兼容模式)"
    fi
    for proof_file in "${proof_files[@]}"; do
        cmd+=(--proof "$proof_file")
    done
    "${cmd[@]}" 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
    local status=${PIPESTATUS[0]}
    set -e

    if [ $status -ne 0 ]; then
        log_error "演示聚合失败"
        return 1
    fi

    end_timer "演示聚合"
}

verify_proofs() {
    log "验证证明..."
    start_timer "证明验证"

    if [ ! -d "$OUTPUT_DIR" ]; then
        log_error "输出目录不存在: $OUTPUT_DIR"
        return 1
    fi

    local proof_files=($(find "$OUTPUT_DIR" -name "*.proof" 2>/dev/null))

    if [ ${#proof_files[@]} -eq 0 ]; then
        log_warn "未找到证明文件"
        return 0
    fi

    log "找到 ${#proof_files[@]} 个证明文件"

    # 若存在 stage_batch 产物，则优先验证 batch（Rust 侧会遍历并验证各 stage），并跳过 manifest 里列出的 leaf proof，
    # 避免重复计时。注意：batch 文件名不一定包含 `_stage_batch`，因此这里同时检查 JSON 字段 proof_type。
    local -a stage_batch_bases=()
    declare -A stage_batch_leaf_files=()
    local f base stem
    for f in "${proof_files[@]}"; do
        base="$(basename "$f")"
        stem="${base%.proof}"
        # 跳过单个 stage proof（它不是 batch 本体）
        if [[ "$base" =~ _stage[0-9][0-9]\.proof$ ]]; then
            continue
        fi
        if [[ "$base" =~ _stage_batch\.proof$ ]]; then
            stage_batch_bases+=("$stem")
            # 从 batch JSON 的 stage_manifest 收集 leaf proof 文件名，供后续跳过重复验证。
            while IFS= read -r leaf; do
                [ -n "$leaf" ] && stage_batch_leaf_files["$leaf"]=1
            done < <(python - <<PY 2>/dev/null || true
import json, os, sys
try:
    raw=json.load(open(${f@Q}))
    mp=raw.get("stage_manifest")
    if not mp or mp=="stage-hash-disabled":
        raise SystemExit(0)
    # manifest 可能是相对路径：相对于 batch proof 所在目录
    if not os.path.isabs(mp):
        mp=os.path.join(os.path.dirname(${f@Q}), mp)
    man=json.load(open(mp))
    for st in man.get("stages",[]) or []:
        p=st.get("proof_path")
        if p:
            sys.stdout.write(os.path.basename(p)+"\\n")
except Exception:
    raise SystemExit(0)
PY
)
            continue
        fi
        # 解析 proof_type（pretty json 不能可靠 grep），容错失败则忽略。
        if python - <<PY >/dev/null 2>&1
import json
try:
    raw=json.load(open(${f@Q}))
    pt=str(raw.get("proof_type",""))
    raise SystemExit(0 if pt.endswith("_stage_batch") else 1)
except Exception:
    raise SystemExit(1)
PY
        then
            stage_batch_bases+=("$stem")
            while IFS= read -r leaf; do
                [ -n "$leaf" ] && stage_batch_leaf_files["$leaf"]=1
            done < <(python - <<PY 2>/dev/null || true
import json, os, sys
try:
    raw=json.load(open(${f@Q}))
    pt=str(raw.get("proof_type",""))
    if not pt.endswith("_stage_batch"):
        raise SystemExit(0)
    mp=raw.get("stage_manifest")
    if not mp or mp=="stage-hash-disabled":
        raise SystemExit(0)
    if not os.path.isabs(mp):
        mp=os.path.join(os.path.dirname(${f@Q}), mp)
    man=json.load(open(mp))
    for st in man.get("stages",[]) or []:
        p=st.get("proof_path")
        if p:
            sys.stdout.write(os.path.basename(p)+"\\n")
except Exception:
    raise SystemExit(0)
PY
)
        fi
    done
    local has_stage_batch=false
    if [ ${#stage_batch_bases[@]} -gt 0 ]; then
        has_stage_batch=true
    fi
    local -a ordered=()
    for f in "${proof_files[@]}"; do
        base="$(basename "$f")"
        stem="${base%.proof}"
        if [ "$has_stage_batch" = true ] && [ -n "${stage_batch_leaf_files[$base]:-}" ]; then
            continue
        fi
        if [ "$has_stage_batch" = true ] && [[ "$base" =~ _stage[0-9][0-9]\.proof$ ]]; then
            local base_prefix="${stem%_stage??}"
            local skip=false
            local b
            for b in "${stage_batch_bases[@]}"; do
                if [ "$b" = "$base_prefix" ]; then
                    skip=true
                    break
                fi
            done
            if [ "$skip" = true ]; then
                continue
            fi
        fi
        ordered+=("$f")
    done

    for proof_file in "${ordered[@]}"; do
        log "验证(密码学): $(basename "$proof_file")"
        log_debug "验证文件路径: $proof_file"

        # staged inference 产物可能在同一输出目录里残留旧的 *_stageXX.proof（不同 stage_count/chunk 配置）。
        # 若存在 stage_hash_records/<base>/manifest.json，则以 manifest.stage_count 为准跳过过期 stage proof，
        # 避免 verify 被旧文件误伤（论文复现实验建议每次使用新的 OUTPUT_DIR）。
        local base_name
        base_name="$(basename "$proof_file")"
        if [[ "$base_name" =~ _stage([0-9][0-9])\.proof$ ]]; then
            local stage_idx="${BASH_REMATCH[1]}"
            local stage_base="${base_name%_stage${stage_idx}.proof}"
            local manifest_path="$OUTPUT_DIR/stage_hash_records/$stage_base/manifest.json"
            if [ -f "$manifest_path" ]; then
                local stage_count
                stage_count="$(python - <<PY
import json, sys
try:
    data=json.load(open(${manifest_path@Q}))
    print(int(data.get("stage_count", 0)))
except Exception:
    print(0)
PY
)"
                if [[ "$stage_count" =~ ^[0-9]+$ ]] && [ "$stage_count" -gt 0 ]; then
                    # stage_idx 是 2 位字符串，转成十进制
                    local stage_idx_num=$((10#$stage_idx))
                    if [ "$stage_idx_num" -ge "$stage_count" ]; then
                        log_warn "跳过过期 stage proof: ${base_name}（manifest.stage_count=${stage_count}，请清理 OUTPUT_DIR 或重新生成证明）"
                        continue
                    fi
                fi
            fi
        fi

        # 若二进制支持 verify-proof，则执行真实密码学验证并输出计时。
        # 默认不再回退到旧的 JSON status 检查（避免误把“未验证”当成“已验证”）。
        local allow_fallback
        allow_fallback="$(echo "${VERIFY_ALLOW_STATUS_FALLBACK:-false}" | tr '[:upper:]' '[:lower:]')"
        local require_cache
        require_cache="$(echo "${VERIFY_REQUIRE_CACHE:-false}" | tr '[:upper:]' '[:lower:]')"
        local -a verify_args=("$BIN" verify-proof --proof "$proof_file" --metrics-json)
        if [[ "$require_cache" =~ ^(1|true|yes|on)$ ]]; then
            verify_args+=(--require-cache)
        fi

        local has_verify_proof=false
        if "$BIN" --help 2>/dev/null | grep -q "verify-proof"; then
            has_verify_proof=true
        fi

        if [ "$has_verify_proof" = true ]; then
            set +e
            # 统一在 model/ 目录运行：兼容 proof artifact 里写入的相对路径（如 ../model/...）。
            (cd "$PROJECT_ROOT" && "${verify_args[@]}") 2>&1 | filter_proxyzk_output | tee -a "$LOG_FILE"
            local status=${PIPESTATUS[0]}
            set -e
            if [ $status -eq 0 ]; then
                log "  ✅ verify-proof 通过"
                continue
            fi
            if [[ "$allow_fallback" =~ ^(1|true|yes|on)$ ]]; then
                log_warn "verify-proof 失败（status=$status）；按 VERIFY_ALLOW_STATUS_FALLBACK 回退到 JSON status 检查: $(basename "$proof_file")"
            else
                log_error "verify-proof 失败（status=$status）：$(basename "$proof_file")"
                return 1
            fi
        else
            if [[ "$allow_fallback" =~ ^(1|true|yes|on)$ ]]; then
                log_warn "二进制不支持 verify-proof；按 VERIFY_ALLOW_STATUS_FALLBACK 回退到 JSON status 检查: $(basename "$proof_file")"
            else
                log_error "二进制不支持 verify-proof，且未开启 VERIFY_ALLOW_STATUS_FALLBACK=1：无法进行密码学验证"
                return 1
            fi
        fi

        if grep -q "\"status\": \"generated\"" "$proof_file"; then
            log "  ⚠️ 仅通过 status 检查（非密码学验证）"
        else
            log_error "验证失败: $(basename "$proof_file")"
            return 1
        fi
    done

    # 可选：强绑定 training proof 与 mutual_enhanced proof，避免“训练用 A、互学习用 B”的产物混用。
    # 绑定规则：training.public_inputs_hex[1]（logits_hash） == mutual_enhanced.public_inputs_hex[1]（student_hash）
    local bind_flag
    bind_flag="$(echo "${VERIFY_BIND_TRAINING_MUTUAL:-false}" | tr '[:upper:]' '[:lower:]')"
    if [[ "$bind_flag" =~ ^(1|true|yes|on)$ ]]; then
        local bind_strict
        bind_strict="$(echo "${VERIFY_BIND_STRICT:-true}" | tr '[:upper:]' '[:lower:]')"
        log "🔗 绑定检查: training ↔ mutual_enhanced (logits_hash == student_hash)"
        set +e
        python - <<PY
import glob, json, os, sys

out_dir = os.environ.get("OUTPUT_DIR") or "."
strict = (os.environ.get("VERIFY_BIND_STRICT", "true").strip().lower() not in ("0","false","no","off","disable","disabled"))

proof_files = sorted(glob.glob(os.path.join(out_dir, "*.proof")))

def key_of(d):
    c = d.get("client")
    r = d.get("round")
    return (c if c is not None else "none", r if r is not None else "none")

def get_hash(d):
    pub = d.get("public_inputs_hex") or []
    if not isinstance(pub, list) or len(pub) < 2:
        return None
    h = pub[1]
    return h.lower() if isinstance(h, str) else None

pairs = {}
for path in proof_files:
    try:
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        continue
    pt = d.get("proof_type")
    if pt not in ("training", "mutual"):
        continue
    if pt == "mutual" and d.get("circuit_variant") != "mutual_enhanced":
        continue
    h = get_hash(d)
    if not h:
        continue
    k = key_of(d)
    rec = pairs.setdefault(k, {"training": [], "mutual": []})
    rec[pt].append((path, h))

errors = []
checked = 0
skipped_multi = 0
missing = 0

for k, rec in sorted(pairs.items(), key=lambda kv: str(kv[0])):
    tr = rec["training"]
    mu = rec["mutual"]
    if not tr or not mu:
        missing += 1
        if strict:
            errors.append(f"[bind] missing proof for client={k[0]} round={k[1]} (training={len(tr)} mutual={len(mu)})")
        continue
    if len(tr) != 1 or len(mu) != 1:
        skipped_multi += 1
        msg = f"[bind] multiple proofs for client={k[0]} round={k[1]} (training={len(tr)} mutual={len(mu)}); skip"
        if strict:
            errors.append(msg)
        else:
            print("⚠️  " + msg)
        continue
    (tr_path, tr_hash), (mu_path, mu_hash) = tr[0], mu[0]
    checked += 1
    if tr_hash != mu_hash:
        errors.append(
            f\"[bind] hash mismatch client={k[0]} round={k[1]}\\n  training={os.path.basename(tr_path)}\\n  mutual={os.path.basename(mu_path)}\\n  training_hash={tr_hash}\\n  mutual_hash={mu_hash}\"
        )

if errors:
    for e in errors:
        print("❌ " + e)
    sys.exit(2)

print(f"✅ bind ok: checked={checked} missing={missing} skipped_multi={skipped_multi} strict={strict}")
PY
        local status=${PIPESTATUS[0]}
        set -e
        if [ $status -ne 0 ]; then
            log_error "绑定检查失败（status=$status）：training↔mutual_enhanced hash 不一致或缺失"
            return 1
        fi
    fi

    end_timer "证明验证"
    log "✅ 验证完成"
}

list_available_files() {
    log "列出Python训练输出文件..."
    start_timer "文件列表"

    if [ ! -d "$PROOF_DIR" ]; then
        log_error "输入目录不存在: $PROOF_DIR"
        return 1
    fi

    log ""
    log "=== ONNX模型 ==="
    find "$PROOF_DIR" -name "*.onnx" 2>/dev/null | sort || log "  (无)"

    log ""
    log "=== 训练证明输入 ==="
    find "$PROOF_DIR" -name "*weights_old.json" 2>/dev/null | sort || log "  (无)"
    find "$PROOF_DIR" -name "*gradients.json" 2>/dev/null | sort || log "  (无)"
    find "$PROOF_DIR" -name "*weights_new.json" 2>/dev/null | sort || log "  (无)"

    log ""
    log "=== DP证明输入 ==="
    find "$PROOF_DIR" -name "*dp_noise*.json" 2>/dev/null | sort || log "  (无)"

    log ""
    log "=== 推理证明输入 ==="
    find "$PROOF_DIR" -name "input_client*.json" 2>/dev/null | sort || log "  (无)"

    log ""
    log "=== 互学习证明输入 ==="
    find "$PROOF_DIR" -name "*teacher_logits*.json" 2>/dev/null | sort || log "  (无)"
    find "$PROOF_DIR" -name "*noisy_logits*.json" 2>/dev/null | sort || log "  (无)"

    log ""
    log "=== MPI消息记录 ==="
    find "$PROOF_DIR" -name "*message.json" 2>/dev/null | sort || log "  (无)"

    log ""
    log "=== 已生成的证明 ==="
    if [ -d "$OUTPUT_DIR" ]; then
        find "$OUTPUT_DIR" -name "*.proof" -o -name "*.json" 2>/dev/null | sort || log "  (无)"
    else
        log "  输出目录不存在: $OUTPUT_DIR"
    fi

    end_timer "文件列表"
}

show_log_info() {
    log "========================================="
    log "📝 日志管理信息"
    log "========================================="
    log "日志目录: $LOG_DIR"
    log "当前日志: $LOG_FILE"
    log "日志状态: $([ "$ENABLE_LOG" = "true" ] && echo "已启用" || echo "已禁用")"
    log "日志级别: $LOG_LEVEL"
    log "最大保留: $MAX_LOG_FILES 个文件"
    log ""

    if [ -d "$LOG_DIR" ]; then
        local log_files=($(find "$LOG_DIR" -name "zk_run_*.log" 2>/dev/null | sort -r))
        local log_count=${#log_files[@]}

        log "现有日志文件数: $log_count"

        if [ $log_count -gt 0 ]; then
            log ""
            log "最近的日志文件:"
            for ((i=0; i<5 && i<log_count; i++)); do
                local file="${log_files[$i]}"
                local size=$(du -h "$file" | cut -f1)
                local mtime=$(stat -c %y "$file" | cut -d' ' -f1,2 | cut -d'.' -f1)
                log "  $(basename "$file") - $size - $mtime"
            done

            log ""
            log "常用命令:"
            log "  查看最新日志: cat ${log_files[0]}"
            log "  实时监控: tail -f ${log_files[0]}"
            log "  搜索错误: grep ERROR $LOG_DIR/*.log"
            log "  清理日志: rm $LOG_DIR/zk_run_*.log"
        fi
    else
        log_warn "日志目录不存在"
    fi

    log "========================================="
}

# Main function to control the flow of the script
main() {
log "当前配置: ACTION=$ACTION, PROOF_TYPE=$PROOF_TYPE, N_CLIENTS=$N_CLIENTS, N_ROUNDS=$N_ROUNDS"
log "聚合配置: ENABLE_AGGREGATION=$ENABLE_AGGREGATION, PATTERN=$AGGREGATION_PATTERN"
log "日志配置: ENABLE_LOG=$ENABLE_LOG, LOG_LEVEL=$LOG_LEVEL, LOG_FILE=$LOG_FILE"
log "Halo2 参数: k=$K (最大可用行数=2^$K)"
log "脚本开始执行..."
maybe_setup_icicle_frontend_env

    case "$ACTION" in
        help)
            show_help
            ;;
        compile)
            compile_project
            show_time_summary
            ;;
        prove)
            if ! generate_proofs; then
                log_error "批量生成证明失败"
                exit 1
            fi
            if [ "$ENABLE_AGGREGATION" = "true" ]; then
                log ""
                log "检测到启用自动聚合，开始聚合证明..."
                if ! aggregate_proofs; then
                    log_error "聚合过程失败"
                    exit 1
                fi
            fi
            show_time_summary
            ;;
        verify)
            verify_proofs
            show_time_summary
            ;;
        list)
            list_available_files
            show_time_summary
            ;;
        aggregate)
            aggregate_proofs
            show_time_summary
            ;;
        demo)
            demo_aggregation
            show_time_summary
            ;;
        logs)
            show_log_info
            ;;
        full)
            log "执行完整流程..."
            compile_project
            generate_proofs
            verify_proofs
            if [ "$ENABLE_AGGREGATION" = "true" ]; then
                log ""
                log "执行递归聚合..."
                aggregate_proofs
            fi
            log "🎉 完整流程执行完毕!"
            show_time_summary
            ;;
        *)
            log_error "未知操作: $ACTION"
            show_help
            exit 1
            ;;
    esac
}

cleanup() {
    show_time_summary

    if [ "$ENABLE_LOG" = "true" ]; then
        {
            echo ""
            echo "========================================="
            echo "日志结束时间: $(date '+%Y-%m-%d %H:%M:%S')"
            echo "========================================="
        } >> "$LOG_FILE"
    fi
}

write_stage_duration_report() {
    local proof_type="$1"
    local client="$2"
    local round="$3"
    shift 3
    local records=("$@")
    if [ ${#records[@]} -eq 0 ]; then
        return 0
    fi
    mkdir -p "$OUTPUT_DIR/stage_stats"
    local report_path
    report_path=$(printf "%s/stage_stats/%s_c%s_r%s.json" "$OUTPUT_DIR" "$proof_type" "$client" "$round")
    local tmp_file
    tmp_file=$(mktemp)
    {
        echo "{"
        echo "  \"proof_type\": \"$proof_type\",";
        echo "  \"client\": $client,"
        echo "  \"round\": $round,"
        echo "  \"stages\": ["
        local first=true
        for entry in "${records[@]}"; do
            local idx=${entry%%:*}
            local rest=${entry#*:}
            local stage_k=${rest%%:*}
            local elapsed=${rest##*:}
            if [ "$first" = false ]; then
                echo ","
            fi
            first=false
            printf "    {\"stage_index\": %s, \"k\": %s, \"duration_ms\": %s}" "$idx" "$stage_k" "$elapsed"
        done
        echo "  ]"
        echo "}"
    } > "$tmp_file"
    mv "$tmp_file" "$report_path"
    log "  [stage] 耗时报告已写入: $report_path"
}

trap cleanup EXIT

main "$@"
