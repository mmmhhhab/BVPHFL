//! ProxyZK 推理流水线公共模块。
//!
//! 这里聚合了 ONNX → Halo2 电路映射、阶段化推理、Nova 折叠等
//! 上层调度逻辑，方便 CLI 和脚本在 Rust 端复用相同的数据结构。

#[cfg(feature = "onnx_support")]
pub mod onnx_pipeline;

pub mod aggregation_strategy;
pub mod nova_driver;
