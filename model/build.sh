#!/bin/bash

# ProxyZK v2.0.0 - 构建和测试脚本

set -e

echo "🚀 ProxyZK v2.0.0 - 零知识证明机器学习系统"
echo "=========================================="
echo ""

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 检查Rust环境
check_rust() {
    echo -e "${BLUE}检查 Rust 环境...${NC}"
    if ! command -v cargo &> /dev/null; then
        echo -e "${RED}❌ Cargo 未安装${NC}"
        echo "请访问 https://rustup.rs/ 安装 Rust"
        exit 1
    fi
    echo -e "${GREEN}✅ Rust 环境正常${NC}"
    cargo --version
    echo ""
}

# 清理
clean() {
    echo -e "${BLUE}🧹 清理构建文件...${NC}"
    cargo clean
    echo -e "${GREEN}✅ 清理完成${NC}"
    echo ""
}

# 编译检查
check_compile() {
    echo -e "${BLUE}🔍 检查编译...${NC}"
    if cargo check --all-targets 2>&1 | tee /tmp/cargo_check.log; then
        echo -e "${GREEN}✅ 编译检查通过${NC}"
        return 0
    else
        echo -e "${RED}❌ 编译检查失败${NC}"
        echo "查看详细错误: /tmp/cargo_check.log"
        return 1
    fi
    echo ""
}

# 构建
build() {
    echo -e "${BLUE}🔨 构建项目...${NC}"
    
    echo "Debug模式构建..."
    if cargo build 2>&1 | tee /tmp/cargo_build_debug.log; then
        echo -e "${GREEN}✅ Debug构建成功${NC}"
    else
        echo -e "${RED}❌ Debug构建失败${NC}"
        return 1
    fi
    
    echo ""
    echo "Release模式构建..."
    if cargo build --release 2>&1 | tee /tmp/cargo_build_release.log; then
        echo -e "${GREEN}✅ Release构建成功${NC}"
    else
        echo -e "${RED}❌ Release构建失败${NC}"
        return 1
    fi
    echo ""
}

# 运行测试
run_tests() {
    echo -e "${BLUE}🧪 运行测试...${NC}"
    
    echo "运行所有单元测试..."
    if cargo test --lib 2>&1 | tee /tmp/cargo_test.log; then
        echo -e "${GREEN}✅ 所有测试通过${NC}"
    else
        echo -e "${RED}❌ 测试失败${NC}"
        echo "查看详细错误: /tmp/cargo_test.log"
        return 1
    fi
    echo ""
}

# 运行示例
run_examples() {
    echo -e "${BLUE}🎯 运行示例...${NC}"
    
    if [ ! -f "./target/release/proxyzk" ]; then
        echo -e "${YELLOW}⚠️  Release版本不存在，先构建...${NC}"
        build
    fi
    
    echo ""
    echo -e "${BLUE}1. 训练证明演示${NC}"
    ./target/release/proxyzk train --k 4
    
    echo ""
    echo -e "${BLUE}2. 推理证明演示${NC}"
    ./target/release/proxyzk infer --k 4
    
    echo ""
    echo -e "${BLUE}3. 差分隐私证明演示${NC}"
    ./target/release/proxyzk dp --k 4
    
    echo ""
    echo -e "${BLUE}4. 互学习证明演示${NC}"
    ./target/release/proxyzk mutual --k 4
    
    echo ""
    echo -e "${BLUE}5. ECDSA签名演示${NC}"
    ./target/release/proxyzk ecdsa --message "Hello ProxyZK"
    
    echo ""
    echo -e "${BLUE}6. 递归聚合演示${NC}"
    ./target/release/proxyzk aggregate --proof-count 5
    
    echo ""
}

# 完整演示
full_demo() {
    echo -e "${BLUE}🎬 完整功能演示${NC}"
    
    if [ ! -f "./target/release/proxyzk" ]; then
        echo -e "${YELLOW}⚠️  Release版本不存在，先构建...${NC}"
        build
    fi
    
    ./target/release/proxyzk demo
    echo ""
}

# 代码格式化
format_code() {
    echo -e "${BLUE}✨ 格式化代码...${NC}"
    cargo fmt --all
    echo -e "${GREEN}✅ 代码格式化完成${NC}"
    echo ""
}

# 代码检查
lint_code() {
    echo -e "${BLUE}🔍 运行 Clippy 检查...${NC}"
    if cargo clippy --all-targets --all-features -- -D warnings; then
        echo -e "${GREEN}✅ Clippy检查通过${NC}"
    else
        echo -e "${YELLOW}⚠️  发现一些警告${NC}"
    fi
    echo ""
}

# 生成文档
generate_docs() {
    echo -e "${BLUE}📚 生成文档...${NC}"
    cargo doc --no-deps --open
    echo -e "${GREEN}✅ 文档生成完成${NC}"
    echo ""
}

# 性能测试
benchmark() {
    echo -e "${BLUE}⚡ 性能测试...${NC}"
    echo "暂未实现"
    echo ""
}

# 打包
package() {
    echo -e "${BLUE}📦 打包项目...${NC}"
    
    # 确保已构建
    if [ ! -f "./target/release/proxyzk" ]; then
        echo "先构建Release版本..."
        build
    fi
    
    # 创建打包目录
    PACKAGE_DIR="proxyzk-v2.0.0"
    rm -rf $PACKAGE_DIR
    mkdir -p $PACKAGE_DIR
    
    # 复制文件
    cp target/release/proxyzk $PACKAGE_DIR/
    cp README.md $PACKAGE_DIR/
    cp Cargo.toml $PACKAGE_DIR/
    cp -r src $PACKAGE_DIR/
    
    # 创建压缩包
    tar -czf ${PACKAGE_DIR}.tar.gz $PACKAGE_DIR
    zip -r ${PACKAGE_DIR}.zip $PACKAGE_DIR
    
    echo -e "${GREEN}✅ 打包完成:${NC}"
    echo "  - ${PACKAGE_DIR}.tar.gz"
    echo "  - ${PACKAGE_DIR}.zip"
    
    # 清理
    rm -rf $PACKAGE_DIR
    echo ""
}

# 帮助信息
show_help() {
    cat << EOF
ProxyZK v2.0.0 - 构建和测试脚本

用法: $0 [命令]

命令:
    check       - 检查编译
    build       - 构建项目（Debug + Release）
    test        - 运行所有测试
    examples    - 运行所有示例
    demo        - 完整功能演示
    format      - 格式化代码
    lint        - 运行 Clippy 检查
    docs        - 生成文档
    benchmark   - 性能测试（暂未实现）
    package     - 打包项目
    clean       - 清理构建文件
    all         - 执行完整流程（check + build + test + examples）
    help        - 显示此帮助信息

示例:
    $0 build        # 构建项目
    $0 test         # 运行测试
    $0 demo         # 完整演示
    $0 all          # 完整流程

EOF
}

# 主流程
main() {
    case "${1:-help}" in
        check)
            check_rust
            check_compile
            ;;
        build)
            check_rust
            build
            ;;
        test)
            check_rust
            run_tests
            ;;
        examples)
            check_rust
            run_examples
            ;;
        demo)
            check_rust
            full_demo
            ;;
        format)
            check_rust
            format_code
            ;;
        lint)
            check_rust
            lint_code
            ;;
        docs)
            check_rust
            generate_docs
            ;;
        benchmark)
            check_rust
            benchmark
            ;;
        package)
            check_rust
            package
            ;;
        clean)
            clean
            ;;
        all)
            check_rust
            echo "🎯 执行完整流程..."
            echo ""
            check_compile && \
            build && \
            run_tests && \
            run_examples && \
            echo -e "${GREEN}🎉 所有步骤完成!${NC}"
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            echo -e "${RED}❌ 未知命令: $1${NC}"
            echo ""
            show_help
            exit 1
            ;;
    esac
}

# 运行主流程
main "$@"
