#!/bin/bash
# ProxyZK 完整工作流示例
# 演示从Python训练到ZK证明生成的完整流程

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log() {
    echo -e "${BLUE}[$(date +%T)]${NC} $*"
}

success() {
    echo -e "${GREEN}✅ $*${NC}"
}

warning() {
    echo -e "${YELLOW}⚠️  $*${NC}"
}

error() {
    echo -e "${RED}❌ $*${NC}"
}

# 配置
N_CLIENTS=${N_CLIENTS:-4}
N_ROUNDS=${N_ROUNDS:-2}
DATASET=${DATASET:-cifar10}
PROOF_DIR=${PROOF_DIR:-model/proof}
OUTPUT_DIR=${OUTPUT_DIR:-proofs}

echo "========================================="
echo "  ProxyZK 完整工作流演示"
echo "========================================="
echo "客户端数: $N_CLIENTS"
echo "训练轮数: $N_ROUNDS"
echo "数据集: $DATASET"
echo "证明输入目录: $PROOF_DIR"
echo "证明输出目录: $OUTPUT_DIR"
echo "========================================="
echo ""

# ============ Step 1: 环境检查 ============
log "Step 1: 检查环境..."

# 检查Rust
if command -v rustc &> /dev/null; then
    RUST_VERSION=$(rustc --version)
    success "Rust已安装: $RUST_VERSION"
else
    error "Rust未安装，请运行: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
    exit 1
fi

# 检查Python
if command -v python &> /dev/null || command -v python3 &> /dev/null; then
    PYTHON_CMD=$(command -v python3 || command -v python)
    PYTHON_VERSION=$($PYTHON_CMD --version)
    success "Python已安装: $PYTHON_VERSION"
else
    error "Python未安装"
    exit 1
fi

# 检查mpirun
if command -v mpirun &> /dev/null; then
    success "MPI已安装"
else
    warning "MPI未安装（如需训练请安装：apt-get install mpich 或 brew install mpich）"
fi

echo ""

# ============ Step 2: 编译ProxyZK ============
log "Step 2: 编译ProxyZK..."

if [ ! -f "Cargo.toml" ]; then
    error "未找到Cargo.toml，请确保在项目根目录运行"
    exit 1
fi

cargo build --release
success "ProxyZK编译完成"

echo ""

# ============ Step 3: 模拟训练输出 ============
log "Step 3: 准备训练输出文件..."

mkdir -p "$PROOF_DIR"

# 如果有真实的训练脚本，可以取消注释下面的行
# log "运行Python训练..."
# mpirun -n $N_CLIENTS python train.py --algorithm ProxyFL --n_rounds $N_ROUNDS --dataset $DATASET

# 否则，创建模拟文件用于演示
log "创建模拟训练输出文件（用于演示）..."

for ((client=0; client<N_CLIENTS; client++)); do
    for ((round=0; round<N_ROUNDS; round++)); do
        log "  生成 Client $client, Round $round 的文件..."
        
        # ONNX文件（创建空文件）
        touch "$PROOF_DIR/model_client${client}_round${round}.onnx"
        
        # Input JSON
        cat > "$PROOF_DIR/input_client${client}_round${round}.json" << EOFINPUT
{
  "input_data": [$(for i in {1..3072}; do echo -n "0.5"; [ $i -lt 3072 ] && echo -n ","; done)]
}
EOFINPUT
        
        # Calibration JSON
        cat > "$PROOF_DIR/calibration_client${client}_round${round}.json" << EOFCALI
[
  [$(for i in {1..3072}; do echo -n "0.5"; [ $i -lt 3072 ] && echo -n ","; done)],
  [$(for i in {1..3072}; do echo -n "0.5"; [ $i -lt 3072 ] && echo -n ","; done)]
]
EOFCALI
        
        # ✅ 训练证明相关文件
        # Gradients
        cat > "$PROOF_DIR/round_${round}_client_${client}_gradients.json" << EOFGRAD
{
  "gradients": [$(for i in {1..100}; do echo -n "0.001"; [ $i -lt 100 ] && echo -n ","; done)],
  "learning_rate": 0.001,
  "optimizer": "sgd"
}
EOFGRAD
        
        # Weights Old
        cat > "$PROOF_DIR/round_${round}_client_${client}_weights_old.json" << EOFWOLD
{
  "weights": [$(for i in {1..100}; do echo -n "0.5"; [ $i -lt 100 ] && echo -n ","; done)]
}
EOFWOLD
        
        # Weights New
        cat > "$PROOF_DIR/round_${round}_client_${client}_weights_new.json" << EOFWNEW
{
  "weights": [$(for i in {1..100}; do echo -n "0.499"; [ $i -lt 100 ] && echo -n ","; done)]
}
EOFWNEW
        
        # Teacher Logits
        cat > "$PROOF_DIR/teacher_logits_client${client}_round${round}.json" << EOFTEACH
{
  "logits": [2.1, -0.5, 1.3, 0.7, -1.2, 0.8, 1.5, -0.3, 0.4, 2.0]
}
EOFTEACH
        
        # DP Noise
        cat > "$PROOF_DIR/dp_noise_client${client}_round${round}.json" << EOFDP
{
  "noise": [0.01, -0.02, 0.01, 0.00, 0.01, -0.01, 0.00, 0.01, -0.01, 0.00]
}
EOFDP
        
        # Noisy Logits
        cat > "$PROOF_DIR/noisy_logits_client${client}_round${round}.json" << EOFNOISY
{
  "logits": [2.11, -0.52, 1.31, 0.70, -1.19, 0.79, 1.50, -0.29, 0.39, 2.00]
}
EOFNOISY
        
        # MPI Message
        cat > "$PROOF_DIR/round_${round}_client_${client}_message.json" << EOFMSG
{
  "from_rank": $client,
  "to_rank": $(( (client + 1) % N_CLIENTS )),
  "round": $round,
  "data_hash": "sha256:abc123def456",
  "timestamp_send": $(date +%s).000,
  "message_type": "weight_exchange"
}
EOFMSG
    done
done

success "训练输出文件准备完成"

# 列出文件
log "生成的文件:"
ls -lh "$PROOF_DIR" | head -20
echo "... (更多文件)"

echo ""

# ============ Step 4: 生成ZK证明 ============
log "Step 4: 生成ZK证明..."

bash zk_run.sh \
    ACTION=prove \
    PROOF_TYPE=all \
    PROOF_DIR="$PROOF_DIR" \
    OUTPUT_DIR="$OUTPUT_DIR" \
    N_CLIENTS=$N_CLIENTS \
    N_ROUNDS=$N_ROUNDS

success "ZK证明生成完成"

echo ""

# ============ Step 5: 验证证明 ============
log "Step 5: 验证ZK证明..."

bash zk_run.sh \
    ACTION=verify \
    OUTPUT_DIR="$OUTPUT_DIR"

success "证明验证完成"

echo ""

# ============ Step 6: 统计信息 ============
log "Step 6: 生成统计报告..."

PROOF_COUNT=$(find "$OUTPUT_DIR" -name "*.proof" 2>/dev/null | wc -l)
INPUT_FILES=$(find "$PROOF_DIR" -name "*.json" 2>/dev/null | wc -l)
ONNX_FILES=$(find "$PROOF_DIR" -name "*.onnx" 2>/dev/null | wc -l)

echo ""
echo "========================================="
echo "  工作流完成统计"
echo "========================================="
echo "证明输入文件:"
echo "  - JSON文件: $INPUT_FILES"
echo "  - ONNX文件: $ONNX_FILES"
echo ""
echo "生成的证明:"
echo "  - 总计: $PROOF_COUNT 个"
echo ""
echo "证明类型分布:"
find "$OUTPUT_DIR" -name "*.proof" 2>/dev/null | while read proof; do
    TYPE=$(grep -o '"proof_type": "[^"]*"' "$proof" | cut -d'"' -f4)
    echo "  - $TYPE"
done | sort | uniq -c
echo ""
echo "输出目录:"
echo "  - 输入: $PROOF_DIR"
echo "  - 输出: $OUTPUT_DIR"
echo "========================================="

success "✨ 完整工作流执行成功!"

echo ""
echo "下一步:"
echo "  1. 查看证明文件: ls -lh $OUTPUT_DIR/"
echo "  2. 检查特定证明: cat $OUTPUT_DIR/training_client0_round0.proof"
echo "  3. 运行Python集成: python examples/python_integration.py"
echo "  4. 查看文档: cat docs/PYTHON_INTEGRATION.md"
