#!/usr/bin/env bash
set -euo pipefail

ARTIFACT_DIR=${1:-examples/inference_mlp/artifacts}

echo "📦 生成示例 fixture 到 ${ARTIFACT_DIR}"
cargo run --example inference_mlp --features onnx_support -- "${ARTIFACT_DIR}" >/dev/null

PARAMS=${PARAMS_PATH:-params/trusted_setup.bin}
if [ ! -f "${PARAMS}" ]; then
  echo "⚠️  未找到 ${PARAMS}，自动执行 proxyzk setup --k 17"
  cargo run --bin proxyzk -- setup --k 17 --output "${PARAMS}" >/dev/null
fi

echo "🧠 运行 proxyzk inference (增强模式)"
cargo run --bin proxyzk --features onnx_support -- \
  inference \
  --params "${PARAMS}" \
  --model "${ARTIFACT_DIR}/model.onnx" \
  --witness "${ARTIFACT_DIR}/inference_witness.json" \
  --lookup-meta "${ARTIFACT_DIR}/softmax_meta.json" \
  --output "${ARTIFACT_DIR}/proof.json" \
  --k 17 >/dev/null

echo "✅ 推理证明完成，输出 ${ARTIFACT_DIR}/proof.json"
