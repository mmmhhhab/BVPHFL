
# 检查文件是否存在
echo "=== 1. 文件检查 ==="
ls -lh src/circuits/proofs/prover.rs 2>&1
ls -lh src/circuits/aggregation/recursive.rs 2>&1
echo ""

# 检查 mod.rs 内容
echo "=== 2. proofs/mod.rs 内容 ==="
cat src/circuits/proofs/mod.rs
echo ""

echo "=== 3. aggregation/mod.rs 内容 ==="
cat src/circuits/aggregation/mod.rs
echo ""

# 检查上层模块
echo "=== 4. circuits/mod.rs 内容 ==="
cat src/circuits/mod.rs
echo ""

# 检查 lib.rs
echo "=== 5. lib.rs 关于 circuits 的声明 ==="
grep "circuits" src/lib.rs
echo ""

# 检查文件开头
echo "=== 6. prover.rs 前10行 ==="
head -10 src/circuits/proofs/prover.rs
echo ""

echo "=== 7. recursive.rs 前10行 ==="
head -10 src/circuits/aggregation/recursive.rs