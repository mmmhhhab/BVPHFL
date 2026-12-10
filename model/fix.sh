#!/bin/bash

# ProxyZK 快速修复脚本

echo "🔧 ProxyZK 快速修复脚本"
echo "================================"
echo ""

# 步骤1: 检查文件
echo "步骤 1: 检查文件完整性..."
MISSING=0

if [ ! -f "src/circuits/proofs/prover.rs" ]; then
    echo "❌ 缺失: src/circuits/proofs/prover.rs"
    MISSING=1
fi

if [ ! -f "src/circuits/aggregation/recursive.rs" ]; then
    echo "❌ 缺失: src/circuits/aggregation/recursive.rs"
    MISSING=1
fi

if [ $MISSING -eq 1 ]; then
    echo ""
    echo "⚠️  检测到缺失文件！"
    echo ""
    echo "解决方案："
    echo "1. 重新解压完整的 proxyzk-v2.0.0-full-aggregation.zip"
    echo "2. 或者从 GitHub/网盘获取完整文件"
    echo ""
    exit 1
fi

echo "✅ 文件完整"
echo ""

# 步骤2: 检查模块声明
echo "步骤 2: 检查模块声明..."

if ! grep -q "pub mod prover;" src/circuits/proofs/mod.rs; then
    echo "⚠️  修复: 添加 prover 模块声明"
    echo "pub mod prover;" >> src/circuits/proofs/mod.rs
fi

if ! grep -q "pub mod recursive;" src/circuits/aggregation/mod.rs; then
    echo "⚠️  修复: 添加 recursive 模块声明"
    echo "pub mod recursive;" >> src/circuits/aggregation/mod.rs
fi

echo "✅ 模块声明正确"
echo ""

# 步骤3: 清理并重新编译
echo "步骤 3: 清理并重新编译..."
echo ""

cargo clean
echo "✅ 清理完成"
echo ""

echo "开始编译..."
if cargo build --release 2>&1 | tee /tmp/build.log; then
    echo ""
    echo "🎉 编译成功！"
    echo ""
    echo "运行演示:"
    echo "  ./target/release/proxyzk demo"
else
    echo ""
    echo "❌ 编译失败"
    echo ""
    echo "请查看错误日志: /tmp/build.log"
    echo ""
    echo "常见问题："
    echo "1. 确保 Rust 版本 >= 1.70"
    echo "2. 运行 'cargo update' 更新依赖"
    echo "3. 检查是否所有 .rs 文件都存在"
fi
