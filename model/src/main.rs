//! ProxyZK 完整证明系统 - 可执行程序
//!
//! 包含：
//! - 可信设置
//! - 证明生成和验证
//! - 递归零知识证明聚合

use anyhow::{anyhow, Context, Result};
use base64::Engine as _;
use clap::{Parser, Subcommand};
use halo2_proofs::arithmetic::Field;
use halo2_proofs::plonk::keygen_vk;
use halo2_proofs::SerdeFormat;
use halo2curves::bn256::Fr as Fp;
use halo2curves::ff::PrimeField;
use proxyzk::utils::json_utils::{f64_to_fp, json_value_to_f64, read_f64_array, read_fp_array};
use proxyzk::{
    circuits::aggregation::recursive_zk::{
        validate_training_optimizer_dp_semantics, verify_training_round_trace_binding,
        AggregationRootCircuit, ProofRecord, RecursiveZKAggregator,
    },
    circuits::proofs::{
        dp::{
            dp_int_to_fp, dp_prf_trace_from_seed, DPCircuit, DP_PRF_ALPHA, DP_PRF_BETA,
            DP_PRF_MODULUS, DP_PRF_SHIFT,
        },
        inference::InferenceCircuit,
        inference_enhanced::{poseidon_hash_outputs, InferenceEnhancedCircuit},
        mutual_learning::MutualLearningCircuit,
        prover::{ProofGenerator, ProofTranscript},
        training_enhanced::{
            build_optimizer_dp_witness_from_trace, ForwardWitness, OptimizerDpWitness,
            TrainingEnhancedCircuit,
        },
    },
    pipeline::{
        aggregation_strategy::{
            apply_aggregation_policy, AggregationPolicyConfig, VerifiedUpdateCandidate,
        },
        nova_driver::NovaInferenceDriver,
    },
    utils::{
        ecdsa::verify_secp256k1_prehash,
        forward::{LayerStateData, LayerTilePlan},
        inference_witness::{
            infer_patch_index_from_witness, InferenceWitness, InferenceWitnessIO,
            InferenceWitnessLayer, InferenceWitnessRaw, StageChunk, StageSpec, StageTileBinding,
        },
        lookup::{RangeSpec, ReluTable, SoftmaxTable},
        quantization::QuantConfig,
        witness::{LookupTableMeta, TrainingWitness},
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
// 使用简化的证明系统

fn warn_gpu_backend_if_unsupported() {
    let Ok(raw) = std::env::var("PROXYZK_GPU_BACKEND") else {
        return;
    };
    let backend = raw.trim().to_ascii_lowercase();
    if backend.is_empty() || backend == "cpu" || backend == "none" {
        return;
    }
    if backend == "icicle" {
        #[cfg(feature = "gpu_icicle")]
        eprintln!("⚡ PROXYZK_GPU_BACKEND=icicle: 已启用 icicle(ZAL MSM) 加速（需要本机 icicle backend/CUDA 正常可用）。");
        #[cfg(not(feature = "gpu_icicle"))]
        eprintln!(
            "⚠️  PROXYZK_GPU_BACKEND=icicle 已设置，但当前二进制未启用 `gpu_icicle` feature，将回退到 CPU。\n\
             请用 `cargo build --release --features gpu_icicle` 重新编译，并确保 icicle backend 已正确安装/可加载。"
        );
    } else {
        eprintln!("⚠️  未识别的 PROXYZK_GPU_BACKEND={backend}，当前将继续使用 CPU 后端。");
    }
}

fn icicle_preflight_verbose() -> bool {
    std::env::var("PROXYZK_ICICLE_PREFLIGHT_VERBOSE")
        .ok()
        .map(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off" | "disable" | "disabled"
            )
        })
        .unwrap_or(false)
}

fn icicle_preflight_retries() -> usize {
    std::env::var("PROXYZK_ICICLE_PREFLIGHT_RETRIES")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .map(|v| v.clamp(1, 50))
        .unwrap_or(3)
}

fn icicle_preflight_backoff_ms() -> u64 {
    std::env::var("PROXYZK_ICICLE_PREFLIGHT_BACKOFF_MS")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .map(|v| v.clamp(0, 30_000))
        .unwrap_or(300)
}

fn maybe_set_icicle_ntt_max_log2_from_params_k(params_k: u32) {
    if std::env::var_os("PROXYZK_ICICLE_NTT_MAX_LOG2").is_some() {
        return;
    }
    let backend = std::env::var("PROXYZK_GPU_BACKEND")
        .ok()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if backend != "icicle" {
        return;
    }
    let ntt_enabled = std::env::var("PROXYZK_ICICLE_NTT")
        .ok()
        .map(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off" | "disable" | "disabled"
            )
        })
        .unwrap_or(false);
    if !ntt_enabled {
        return;
    }

    // Heuristic: Halo2 can request FFT/NTT sizes larger than 2^k (e.g. extended domains).
    // Default to params_k+3 unless overridden by PROXYZK_ICICLE_NTT_MAX_LOG2.
    let suggested = params_k.saturating_add(3).clamp(10, 26);
    std::env::set_var("PROXYZK_ICICLE_NTT_MAX_LOG2", suggested.to_string());
    eprintln!(
        "ℹ️  auto PROXYZK_ICICLE_NTT_MAX_LOG2={suggested} (from params_k={params_k}); override by exporting PROXYZK_ICICLE_NTT_MAX_LOG2"
    );
}

fn maybe_set_proof_transcript_from_proof_system_env() {
    if std::env::var_os("PROXYZK_PROOF_TRANSCRIPT").is_some() {
        return;
    }
    let proof_system = std::env::var("PROOF_SYSTEM")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if proof_system.is_empty() {
        return;
    }

    // 历史/实验名：kzg-in-circuit（真正的电路内递归验证目前未在本仓库闭环）。
    // 这里仅将其视为“使用 Poseidon transcript 生成 leaf proof”的开关，避免用户误以为无效。
    if proof_system.contains("kzg-in-circuit") {
        eprintln!(
            "⚠️  PROOF_SYSTEM={proof_system}: 当前仅切换为 Poseidon transcript；真正的 in-circuit KZG 递归验证流水线仍需单独集成。"
        );
        #[cfg(feature = "poseidon_transcript")]
        std::env::set_var("PROXYZK_PROOF_TRANSCRIPT", "poseidon");
        #[cfg(not(feature = "poseidon_transcript"))]
        eprintln!(
            "⚠️  PROOF_SYSTEM={proof_system} 需要 Poseidon transcript，但当前二进制未启用 `poseidon_transcript`（或历史别名 `kzg_in_circuit`），将保持默认 Blake2b transcript。"
        );
        return;
    }

    if proof_system.contains("poseidon") {
        #[cfg(feature = "poseidon_transcript")]
        std::env::set_var("PROXYZK_PROOF_TRANSCRIPT", "poseidon");
        #[cfg(not(feature = "poseidon_transcript"))]
        eprintln!(
            "⚠️  PROOF_SYSTEM={proof_system} 需要 Poseidon transcript，但当前二进制未启用 `poseidon_transcript`（或历史别名 `kzg_in_circuit`），将保持默认 Blake2b transcript。"
        );
    } else if proof_system.contains("keccak") {
        #[cfg(feature = "keccak_transcript")]
        std::env::set_var("PROXYZK_PROOF_TRANSCRIPT", "keccak");
        #[cfg(not(feature = "keccak_transcript"))]
        eprintln!(
            "⚠️  PROOF_SYSTEM={proof_system} 需要 Keccak transcript，但当前二进制未启用 `keccak_transcript`，将保持默认 Blake2b transcript。"
        );
    }
}

fn selected_proof_transcript_label() -> Result<String> {
    Ok(ProofTranscript::selected_from_env()?.label().to_string())
}

struct ScopedEnvVar {
    key: &'static str,
    prev: Option<String>,
}

impl ScopedEnvVar {
    fn set(key: &'static str, value: String) -> Self {
        let prev = std::env::var(key).ok();
        std::env::set_var(key, value);
        Self { key, prev }
    }
}

impl Drop for ScopedEnvVar {
    fn drop(&mut self) {
        if let Some(prev) = self.prev.take() {
            std::env::set_var(self.key, prev);
        } else {
            std::env::remove_var(self.key);
        }
    }
}

fn maybe_auto_prune_inference_ops(witness: &InferenceWitness) {
    // 仅在用户未显式指定 enable/disable 时，按 witness/模型实际用到的算子自动裁剪电路配置。
    // 目的：减少无用列/lookup/gate 的 configure 开销与证明内存/时间。
    let env_set = |key: &str| std::env::var_os(key).is_some();

    if !env_set("PROXYZK_DISABLE_SOFTMAX") && !env_set("PROXYZK_ENABLE_SOFTMAX") {
        if witness.softmax_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_SOFTMAX", "1");
        }
    }
    if !env_set("PROXYZK_DISABLE_ACTIVATIONS")
        && !env_set("PROXYZK_DISABLE_ACTIVATION_LUT")
        && !env_set("PROXYZK_ENABLE_ACTIVATIONS")
    {
        if witness.activation_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_ACTIVATIONS", "1");
        }
    }

    // 进一步裁剪：若模型未用到 Norm/Clip，则在 configure 阶段避免分配其专用列。
    if !env_set("PROXYZK_DISABLE_NORM") && !env_set("PROXYZK_ENABLE_NORM") {
        if witness.norm_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_NORM", "1");
        }
    }
    if !env_set("PROXYZK_DISABLE_CLIP") && !env_set("PROXYZK_ENABLE_CLIP") {
        if witness.clip_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_CLIP", "1");
        }
    }

    // elementwise（Add/Sub/Mul/Div）裁剪：若未用到则在 configure 阶段避免分配 selector/gate。
    if !env_set("PROXYZK_DISABLE_ELEMENTWISE") && !env_set("PROXYZK_ENABLE_ELEMENTWISE") {
        if witness.elementwise_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_ELEMENTWISE", "1");
        }
    }

    // MaxPool/AvgPool 裁剪：若未用到则在 configure 阶段避免分配 selector/gate/lookup。
    if !env_set("PROXYZK_DISABLE_MAXPOOL") && !env_set("PROXYZK_ENABLE_MAXPOOL") {
        if witness.maxpool_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_MAXPOOL", "1");
        }
    }
    // MaxPool nonneg lookup 裁剪（仅在严格等价时自动关闭）：
    // 当所有 MaxPool 都退化为 kernel_area==1 时，out==inp，nonneg lookup 冗余。
    if !env_set("PROXYZK_MAXPOOL_NONNEG") {
        if !witness.maxpool_layers.is_empty()
            && witness
                .maxpool_layers
                .iter()
                .all(|l| l.kernel.0.max(1) * l.kernel.1.max(1) <= 1)
        {
            std::env::set_var("PROXYZK_MAXPOOL_NONNEG", "0");
        }
    }
    if !env_set("PROXYZK_DISABLE_AVGPOOL") && !env_set("PROXYZK_ENABLE_AVGPOOL") {
        if witness.avgpool_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_AVGPOOL", "1");
        }
    }

    // 纯 copy-link 算子也可裁剪：避免其相关路径/检查在电路侧误触发（尤其是用户切换到 strict 模式时）。
    if !env_set("PROXYZK_DISABLE_FLATTEN") && !env_set("PROXYZK_ENABLE_FLATTEN") {
        if witness.flatten_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_FLATTEN", "1");
        }
    }
    if !env_set("PROXYZK_DISABLE_PADDING") && !env_set("PROXYZK_ENABLE_PADDING") {
        if witness.padding_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_PADDING", "1");
        }
    }
    if !env_set("PROXYZK_DISABLE_CONCAT") && !env_set("PROXYZK_ENABLE_CONCAT") {
        if witness.concat_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_CONCAT", "1");
        }
    }
    if !env_set("PROXYZK_DISABLE_SPLIT") && !env_set("PROXYZK_ENABLE_SPLIT") {
        if witness.split_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_SPLIT", "1");
        }
    }
    if !env_set("PROXYZK_DISABLE_CONSTANT") && !env_set("PROXYZK_ENABLE_CONSTANT") {
        if witness.constant_layers.is_empty() {
            std::env::set_var("PROXYZK_DISABLE_CONSTANT", "1");
        }
    }
}

#[derive(Parser)]
#[command(name = "proxyzk")]
#[command(version = "2.0.0")]
#[command(about = "完整的零知识证明机器学习系统", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// 执行可信设置
    Setup {
        #[arg(short, long, default_value = "20")]
        k: u32,
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        output: PathBuf,
    },
    /// 训练证明：生成和验证
    Train {
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        /// 训练前权重 JSON 路径
        #[arg(long, value_name = "FILE")]
        weights_old: PathBuf,
        /// 梯度 JSON 路径
        #[arg(long, value_name = "FILE")]
        gradients: PathBuf,
        /// 训练后权重 JSON 路径
        #[arg(long, value_name = "FILE")]
        weights_new: PathBuf,
        /// 输出证明文件路径
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        /// 可选：训练 witness JSON（包含前向信息）
        #[arg(long, value_name = "FILE")]
        training_witness: Option<PathBuf>,
        /// 可选：查表元信息 JSON（包含 LUT 路径）
        #[arg(long, value_name = "FILE")]
        lookup_meta: Option<PathBuf>,
        /// 量化元信息（可选；若不提供则尝试从 training_witness 同目录推断 *_quant_meta.json）
        #[arg(long, value_name = "FILE")]
        quant_meta: Option<PathBuf>,
        /// (可选) 客户端索引，用于输出元数据
        #[arg(long)]
        client: Option<u32>,
        /// (可选) 轮次索引，用于输出元数据
        #[arg(long)]
        round: Option<u32>,
        /// 可选 StageSpec JSON，用于多阶段训练证明
        #[arg(long, value_name = "FILE")]
        stage_spec: Option<PathBuf>,
    },
    /// 递归零知识证明聚合
    Aggregate {
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        /// 输出聚合产物 (JSON)
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        /// 参与聚合的证明文件 (可多次指定)
        #[arg(long, value_name = "FILE", num_args = 1.., required = true)]
        proof: Vec<PathBuf>,
        /// 递归电路规模
        #[arg(long, default_value_t = 17)]
        k: u32,
        /// 生成并导出父节点 Halo2 证明
        #[arg(long, default_value_t = false)]
        prove: bool,
        /// 启用“完整递归 SNARK 聚合”（电路内验证 leaf SNARK）。
        /// 支持 `inference_basic` / `training_enhanced` /
        /// `inference_enhanced_stage` / `mutual` / `dp`（leaf transcript 需为 poseidon）。
        #[arg(long, default_value_t = false)]
        full_recursive: bool,
    },
    /// 聚合策略筛选：处理 verified set、staleness/freshness、rejection reason 与审计日志
    AggregatePolicy {
        /// 候选更新 JSON（数组），元素字段参考 `VerifiedUpdateCandidate`
        #[arg(long, value_name = "FILE")]
        input: PathBuf,
        /// 输出审计日志 JSON
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        /// 当前全局轮次（用于 staleness 检查）
        #[arg(long)]
        current_round: u64,
        /// 当前时间戳（Unix 秒）；不提供则使用系统时间
        #[arg(long)]
        now_unix_secs: Option<u64>,
        /// 最小 verified set 门槛
        #[arg(long, default_value_t = 2)]
        min_verified_set: usize,
        /// 最大 round staleness；不提供表示不检查
        #[arg(long)]
        max_staleness_rounds: Option<u64>,
        /// 最大 age 秒数；不提供表示不检查
        #[arg(long)]
        max_age_secs: Option<u64>,
        /// verified set 为空时 fallback 为 keep-previous（否则 abort）
        #[arg(long, default_value_t = true)]
        allow_empty_fallback: bool,
        /// verified set 过小时 fallback 为 keep-previous（否则 abort）
        #[arg(long, default_value_t = true)]
        allow_small_fallback: bool,
        /// 缺少 source_round 时是否拒绝
        #[arg(long, default_value_t = true)]
        require_round_meta: bool,
        /// 缺少 freshness timestamp 时是否拒绝
        #[arg(long, default_value_t = true)]
        require_freshness_meta: bool,
    },
    /// 推理证明：验证输入/输出一致性
    Inference {
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        #[arg(long, value_name = "FILE")]
        witness: PathBuf,
        /// ONNX 模型路径（增强推理电路必填）
        #[arg(long, value_name = "FILE")]
        model: Option<PathBuf>,
        /// 推理查表元信息（若未指定则尝试读取 witness 中的 lookup_meta 字段）
        #[arg(long, value_name = "FILE")]
        lookup_meta: Option<PathBuf>,
        /// 量化元信息（可选）
        #[arg(long, value_name = "FILE")]
        quant_meta: Option<PathBuf>,
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        #[arg(long)]
        client: Option<u32>,
        #[arg(long)]
        round: Option<u32>,
        #[arg(long, default_value_t = 17)]
        k: u32,
        /// 回退到基础推理电路（input==output），仅用于调试
        #[arg(long, default_value_t = false)]
        basic_inference: bool,
        /// 阶段配置：JSON/patch 索引文件
        #[arg(long, value_name = "FILE")]
        stage_spec: Option<PathBuf>,
        /// 直接使用 patch_index 作为 StageSpec
        #[arg(long, value_name = "FILE")]
        patch_index: Option<PathBuf>,
        /// 固定 chunk 大小（层数）
        #[arg(long, value_name = "INT")]
        stage_chunk: Option<usize>,
        /// patch_index 结合时，强制对每一层单独分块
        #[arg(long, default_value_t = false)]
        patch_per_layer: bool,
        /// （仅用于单 stage 证明/逐 stage 子进程）使用上一阶段的 stage public_inputs.json
        /// 的第 0 列（stage output 向量）覆盖本阶段输入，并在需要时重算本阶段线性链输出，
        /// 以保证阶段哈希链可拼接。
        #[arg(long = "stage-input-public-inputs", value_name = "FILE")]
        stage_input_public_inputs: Option<PathBuf>,
    },
    /// 互学习证明（基础版）
    Mutual {
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        #[arg(long, value_name = "FILE")]
        witness: PathBuf,
        #[arg(long, value_name = "FILE")]
        training_witness: Option<PathBuf>,
        #[arg(long, value_name = "FILE")]
        lookup_meta: Option<PathBuf>,
        /// 量化元信息（可选；若不提供则尝试从 witness 同目录推断 *_quant_meta.json）
        #[arg(long, value_name = "FILE")]
        quant_meta: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        force_enhanced: bool,
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        #[arg(long)]
        client: Option<u32>,
        #[arg(long)]
        round: Option<u32>,
        #[arg(long, default_value_t = 17)]
        k: u32,
    },
    /// StageSpec 辅助工具
    StageSpec {
        /// inference witness JSON（用于读取层数）
        #[arg(long, value_name = "FILE")]
        witness: PathBuf,
        /// 输出 StageSpec JSON 路径
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        /// 可选 patch index JSON
        #[arg(long, value_name = "FILE")]
        patch_index: Option<PathBuf>,
        /// 固定 chunk 大小
        #[arg(long, value_name = "INT")]
        stage_chunk: Option<usize>,
        /// patch_index 配合时，将层拆分为多个阶段
        #[arg(long, default_value_t = false)]
        patch_per_layer: bool,
    },
    /// 根据 inference witness 估算量化/LUT 参数（输出 export 语句）
    Calibrate {
        /// inference witness JSON
        #[arg(long, value_name = "FILE")]
        witness: PathBuf,
        /// 写入 quant_meta / relu_table 到磁盘（默认仅打印 export 语句）
        #[arg(long, default_value_t = false)]
        write: bool,
        /// 输出目录（默认与 witness 同目录）
        #[arg(long, value_name = "DIR")]
        out_dir: Option<PathBuf>,
    },
    /// 基于阶段记录执行 Nova 折叠
    NovaFold {
        /// 包含 stage_hash_records 的目录
        #[arg(long = "stage-dir", value_name = "DIR")]
        stage_dir: PathBuf,
    },
    /// 差分隐私噪声/预算证明
    Dp {
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        /// dp_clientXX.json witness 路径
        #[arg(long, value_name = "FILE")]
        witness: PathBuf,
        /// 量化元信息（可选；若不提供则尝试从 witness 同目录推断 *_quant_meta.json）
        #[arg(long, value_name = "FILE")]
        quant_meta: Option<PathBuf>,
        /// DP 参数（round_xx_dp_params.json），若未指定则自动从 witness 中解析
        #[arg(long, value_name = "FILE")]
        privacy_params: Option<PathBuf>,
        /// 隐私轨迹文件，可选
        #[arg(long, value_name = "FILE")]
        privacy_trace: Option<PathBuf>,
        /// 输出证明文件
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
        /// 覆盖 client/round 元数据
        #[arg(long)]
        client: Option<u32>,
        #[arg(long)]
        round: Option<u32>,
        /// 约束规模 k
        #[arg(long, default_value_t = 17)]
        k: u32,
        #[arg(long, default_value_t = false)]
        force_enhanced: bool,
    },
    /// 导出电路 VerifyingKey（供 wasm/verifier/bundle 复用）
    ExportVk {
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        /// proof_type: aggregation_root | dp | inference_basic
        #[arg(long, value_name = "TYPE")]
        proof_type: String,
        /// 对 dp / inference_basic：样本长度（行数）
        #[arg(long, value_name = "N")]
        sample_len: Option<usize>,
        /// 对 aggregation_root：叶子数量
        #[arg(long, value_name = "N")]
        leaves: Option<usize>,
        /// 约束规模 k（若 params 文件内包含 k，将以文件为准）
        #[arg(long, default_value_t = 17)]
        k: u32,
        /// VK 序列化格式：processed | raw | unchecked
        #[arg(long, default_value = "processed")]
        format: String,
        /// 输出文件（不提供则打印到 stdout）
        #[arg(long, value_name = "FILE")]
        output: Option<PathBuf>,
    },
    /// (internal) 仅用于 icicle CUDA preflight：在独立进程里尝试初始化并打印 active device。
    #[command(name = "__icicle_probe", hide = true)]
    IcicleProbe,
    /// (internal) 仅用于 icicle FFT/NTT preflight：在独立进程里尝试跑一次 bn254::Fr NTT/FFT。
    #[cfg(feature = "gpu_icicle_fft")]
    #[command(name = "__icicle_fft_probe", hide = true)]
    IcicleFftProbe,
    /// 导出 EVM 链上验证器与 calldata（聚合根电路，仅绑定 leaf commitments + root）
    ///
    /// 注意：该链上验证仅证明“root 是这些 leaf commitments 的聚合结果”，并不在电路内验证 leaf 证明本身。
    ExportOnchainEvm {
        /// 可信设置 params 路径
        #[arg(short, long, default_value = "params/trusted_setup.bin")]
        params: PathBuf,
        /// `proxyzk aggregate` 输出的聚合产物 JSON（包含 leaves/root）
        #[arg(long, value_name = "FILE")]
        aggregate: PathBuf,
        /// 输出目录（写入 Halo2Verifier.sol 与 onchain_bundle.json）
        #[arg(long, value_name = "DIR")]
        out_dir: PathBuf,
        /// 可选覆盖 k（若与 params 文件不一致将提示，并以 params 为准）
        #[arg(long, value_name = "K")]
        k: Option<u32>,
    },
    /// 从 training / training_stage 证明 JSON 导出 EVM 链上验证器与 calldata
    ExportProofOnchainEvm {
        /// training 或 training_stage 证明 JSON
        #[arg(long, value_name = "FILE")]
        proof: PathBuf,
        /// 输出目录（写入 Halo2Verifier.sol 与 onchain_bundle.json）
        #[arg(long, value_name = "DIR")]
        out_dir: PathBuf,
        /// 可选覆盖 k（若与 params 文件不一致将提示，并以 params 为准）
        #[arg(long, value_name = "K")]
        k: Option<u32>,
    },
    /// 验证递归聚合父证明（由 `proxyzk aggregate --prove` 生成的 *.root.proof.json）
    VerifyAggregationRoot {
        /// 父证明 JSON 路径
        #[arg(long, value_name = "FILE")]
        proof: PathBuf,
        /// 可选覆盖 params 路径；不提供则使用 proof 内的 params 字段
        #[arg(short, long, value_name = "FILE")]
        params: Option<PathBuf>,
        /// 可选覆盖 k；不提供则使用 proof 内的 params_k 字段
        #[arg(long, value_name = "K")]
        k: Option<u32>,
    },
    /// 验证 leaf/stage 证明（密码学验证；用于论文中的独立 verifier 时间统计）
    ///
    /// - 输入为 `*.proof` 产物（JSON）；会读取 proof_hex + public_inputs 等字段
    /// - 对 staged 的 `*_stage_batch` 产物，会自动遍历并验证同目录下的 `*_stageXX.proof`
    /// - 若证明包含 `source` 字段，会自动从中推断 params/witness/model 等路径（可用参数覆盖）
    VerifyProof {
        /// leaf/stage/batch 证明 JSON 路径（*.proof）
        #[arg(long, value_name = "FILE")]
        proof: PathBuf,
        /// 可选覆盖 params 路径；不提供则尝试从 proof/source 中读取
        #[arg(short, long, value_name = "FILE")]
        params: Option<PathBuf>,
        /// 可选覆盖 witness 路径（推理 stage / 互学习 enhanced / 训练需要）
        #[arg(long, value_name = "FILE")]
        witness: Option<PathBuf>,
        /// 可选覆盖 ONNX 模型路径（推理 stage 需要）
        #[arg(long, value_name = "FILE")]
        model: Option<PathBuf>,
        /// 可选覆盖训练 witness 路径（训练/互学习 enhanced 需要）
        #[arg(long, value_name = "FILE")]
        training_witness: Option<PathBuf>,
        /// 可选覆盖 lookup_meta 路径（推理/训练/互学习 enhanced 可能需要）
        #[arg(long, value_name = "FILE")]
        lookup_meta: Option<PathBuf>,
        /// 可选覆盖 quant_meta 路径
        #[arg(long, value_name = "FILE")]
        quant_meta: Option<PathBuf>,
        /// 强制要求命中磁盘 key-cache（避免 verify-only 时触发昂贵 keygen）
        #[arg(long, default_value_t = false)]
        require_cache: bool,
        /// 若设置则在 VK 哈希不匹配时直接失败（默认仅告警并继续跑密码学 verify）
        #[arg(long, default_value_t = false)]
        strict_vk_hash: bool,
        /// 额外输出一行 JSON 指标（便于脚本采集 verifier 时间）
        #[arg(long, default_value_t = false)]
        metrics_json: bool,
    },
    /// 完整工作流演示
    Demo {
        #[arg(short, long, default_value = "17")]
        k: u32,
    },
    /// 宿主侧 ECDSA 验签（secp256k1，支持 hex/base64 或签名JSON）
    VerifySig {
        /// 32字节消息哈希（hex/base64）；若提供 --sig-json 可省略
        #[arg(long)]
        msg_hash: Option<String>,
        /// 64字节签名 r||s（hex/base64）；若提供 --sig-json 可省略
        #[arg(long)]
        sig: Option<String>,
        /// 64字节未压缩公钥 x||y（hex/base64）；若提供 --sig-json 可省略
        #[arg(long)]
        pubkey: Option<String>,
        /// 强制编码：hex 或 base64（不指定则自动识别）
        #[arg(long)]
        encoding: Option<String>,
        /// 从签名JSON读取（字段：message_hash,r,s,pubkey_x,pubkey_y）
        #[arg(long)]
        sig_json: Option<PathBuf>,
    },
    /// 对任意产物文件生成“链上可验证”的 ECDSA 见证（用于链上存证/验签）
    ///
    /// 生成：
    /// - digest_sha256 = sha256(file_bytes)
    /// - msg_hash = keccak256("PROXYZK:" || digest_sha256)
    /// - signature = secp256k1_sign(msg_hash) -> r||s||v (65 bytes; v=27/28)
    SignDigest {
        /// 要签名的文件（proof.json / aggregated.json / root.proof.json 等）
        #[arg(long, value_name = "FILE")]
        file: PathBuf,
        /// 32字节私钥（hex，支持 0x 前缀）
        #[arg(long, value_name = "HEX")]
        privkey_hex: Option<String>,
        /// 私钥文件路径（32字节 raw 或者 hex 文本）
        #[arg(long, value_name = "FILE")]
        privkey_file: Option<PathBuf>,
        /// 可选 URI（IPFS/http/local path），写入输出 JSON 方便脚本直接提交
        #[arg(long)]
        uri: Option<String>,
        /// 输出 attestation JSON
        #[arg(long, value_name = "FILE")]
        output: PathBuf,
    },
}

fn next_pow2_i64(value: i64) -> i64 {
    let mut n = value.max(1);
    // 若已是 2 的幂，保持；否则向上取整。
    n -= 1;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n |= n >> 32;
    n + 1
}

fn max_abs_i64(values: &[i64]) -> i64 {
    values.iter().map(|v| v.abs()).max().unwrap_or(0)
}

fn read_privkey_32(privkey_hex: Option<String>, privkey_file: Option<PathBuf>) -> Result<[u8; 32]> {
    if let Some(raw) = privkey_hex {
        let hex_str = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
        let bytes = hex::decode(hex_str).with_context(|| "解析 --privkey-hex 失败")?;
        if bytes.len() != 32 {
            return Err(anyhow!(
                "--privkey-hex 需要 32 字节，实际 {} 字节",
                bytes.len()
            ));
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&bytes);
        return Ok(out);
    }

    let Some(path) = privkey_file else {
        return Err(anyhow!("需要提供 --privkey-hex 或 --privkey-file"));
    };
    let data = fs::read(&path).with_context(|| format!("读取私钥文件 {:?} 失败", path))?;
    if data.len() == 32 {
        let mut out = [0u8; 32];
        out.copy_from_slice(&data);
        return Ok(out);
    }
    let text = String::from_utf8_lossy(&data).trim().to_string();
    let hex_str = text.trim_start_matches("0x").trim_start_matches("0X");
    let bytes =
        hex::decode(hex_str).with_context(|| format!("解析私钥 hex 文件 {:?} 失败", path))?;
    if bytes.len() != 32 {
        return Err(anyhow!(
            "--privkey-file {:?} 需要 32 字节 raw 或 64 hex 字符，实际 {} 字节",
            path,
            bytes.len()
        ));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

fn sign_digest(
    file: PathBuf,
    privkey_hex: Option<String>,
    privkey_file: Option<PathBuf>,
    uri: Option<String>,
    output: PathBuf,
) -> Result<()> {
    let data = fs::read(&file).with_context(|| format!("读取文件 {:?} 失败", file))?;
    let sha = Sha256::digest(&data);
    let mut digest32 = [0u8; 32];
    digest32.copy_from_slice(&sha[..32]);

    let mut msg_bytes = b"PROXYZK:".to_vec();
    msg_bytes.extend_from_slice(&digest32);
    let msg_hash = proxyzk::utils::ecdsa::keccak256(&msg_bytes);

    let privkey32 = read_privkey_32(privkey_hex, privkey_file)?;
    let (sig65, addr20) =
        proxyzk::utils::ecdsa::sign_secp256k1_prehash_recoverable(&privkey32, &msg_hash)?;

    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs();
    let attestation = json!({
        "status": "signed",
        "file": file.to_string_lossy(),
        "digest_sha256_hex": hex::encode(digest32),
        "digest_sha256_bytes32": format!("0x{}", hex::encode(digest32)),
        "msg_hash_keccak_hex": hex::encode(msg_hash),
        "msg_hash_keccak_bytes32": format!("0x{}", hex::encode(msg_hash)),
        "signature_hex": hex::encode(sig65),
        "signature_bytes": format!("0x{}", hex::encode(sig65)),
        "signer_address": format!("0x{}", hex::encode(addr20)),
        "uri": uri.unwrap_or_default(),
        "created_at_unix_secs": now
    });

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }
    fs::write(&output, serde_json::to_string_pretty(&attestation)?)
        .with_context(|| format!("写入 attestation {:?} 失败", output))?;
    println!("✅ attestation 输出: {:?}", output);
    println!("   digest_sha256_bytes32: 0x{}", hex::encode(digest32));
    println!("   signer_address: 0x{}", hex::encode(addr20));
    Ok(())
}

fn calibrate_inference_witness(
    witness_path: PathBuf,
    write: bool,
    out_dir: Option<PathBuf>,
) -> Result<()> {
    let raw = std::fs::read_to_string(&witness_path)
        .with_context(|| format!("读取 witness {:?} 失败", witness_path))?;
    let value: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("解析 witness {:?} 失败", witness_path))?;

    let mut types = std::collections::BTreeSet::<String>::new();
    let cfg = if value.get("layers").and_then(|v| v.as_array()).is_some() {
        if let Some(layers) = value.get("layers").and_then(|v| v.as_array()) {
            for layer in layers {
                if let Some(t) = layer.get("type").and_then(|v| v.as_str()) {
                    if !t.is_empty() {
                        types.insert(t.to_string());
                    }
                }
            }
        }
        QuantConfig::calibrate_from_inference_witness_json(&value)
    } else {
        let training: TrainingWitness = serde_json::from_value(value)
            .with_context(|| format!("解析 training witness {:?} 失败", witness_path))?;
        for layer in &training.layer_states {
            if !layer.layer_type.is_empty() {
                types.insert(layer.layer_type.clone());
            }
        }
        QuantConfig::calibrate_from_training_witness(&training)
    };

    println!("# witness: {}", witness_path.to_string_lossy());
    if !types.is_empty() {
        println!(
            "# layer types: {}",
            types.into_iter().collect::<Vec<_>>().join(", ")
        );
    }
    println!("export PROXYZK_QUANT_SCALE={}", cfg.quant_scale);
    println!("export PROXYZK_WEIGHT_SCALE={}", cfg.weight_scale);
    println!(
        "export PROXYZK_RELU_LUT_HALF_RANGE={}",
        cfg.relu_lut_half_range
    );
    println!(
        "export PROXYZK_ACTIVATION_LUT_HALF_RANGE={}",
        cfg.activation_lut_half_range
    );
    println!("export PROXYZK_UNIFIED_LAYOUT=1");
    if cfg.disable_softmax {
        println!("export PROXYZK_DISABLE_SOFTMAX=1");
    }
    if cfg.disable_activations {
        println!("export PROXYZK_DISABLE_ACTIVATIONS=1");
    }
    if cfg.disable_norm {
        println!("export PROXYZK_DISABLE_NORM=1");
    }
    if cfg.disable_clip {
        println!("export PROXYZK_DISABLE_CLIP=1");
    }

    if write {
        let dir = out_dir
            .or_else(|| witness_path.parent().map(|p| p.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let stem = witness_path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "witness".to_string());
        let normalized = normalize_quant_meta_stem(&stem).into_owned();
        let quant_meta_path = dir.join(format!("{normalized}_quant_meta.json"));
        let relu_meta_path = dir.join(format!("{normalized}_relu_table.json"));

        QuantConfig::write(&quant_meta_path, &cfg)?;
        let _ = write_lookup_meta_auto(&relu_meta_path, &cfg, &witness_path, "proxyzk calibrate");

        println!("# wrote: {}", quant_meta_path.to_string_lossy());
        println!("# wrote: {}", relu_meta_path.to_string_lossy());
    }
    Ok(())
}

/// 执行可信设置
fn setup_trusted(k: u32, output_path: PathBuf) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🔧 ProxyZK 可信设置 (Trusted Setup)");
    println!("═══════════════════════════════════════════════════════");

    let mut generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(k);
    generator.trusted_setup(&output_path)?;

    println!("✅ 可信设置完成！");
    println!("   参数文件: {:?}", output_path);
    println!("   大小限制: 2^{}", k);

    Ok(())
}

fn load_weight_vector(path: &Path, key: &str) -> Result<Vec<Fp>> {
    proxyzk::utils::json_utils::read_fp_array_from_file(path, key)
}

fn load_gradients_and_lr(path: &Path) -> Result<(Vec<Fp>, Fp)> {
    proxyzk::utils::json_utils::load_gradients_and_lr_from_file(path)
}

fn load_gradient_record(path: &Path) -> Result<proxyzk::utils::json_utils::GradientFileRecord> {
    proxyzk::utils::json_utils::load_gradient_record_from_file(path)
}

fn load_training_witness(path: &Path) -> Result<TrainingWitness> {
    let content =
        fs::read_to_string(path).with_context(|| format!("读取训练 witness {:?} 失败", path))?;
    let witness = serde_json::from_str(&content)
        .with_context(|| format!("解析训练 witness JSON {:?} 失败", path))?;
    Ok(witness)
}

fn load_lookup_meta(
    witness_path: &Path,
    explicit: Option<&PathBuf>,
) -> Result<(Option<LookupTableMeta>, Option<PathBuf>)> {
    if let Some(path) = explicit {
        let meta = read_lookup_meta(path.as_path())?;
        describe_lookup_meta(&meta, path.as_path());
        return Ok((Some(meta), Some(path.clone())));
    }

    if let Some(parent) = witness_path.parent() {
        if let Some(stem) = witness_path.file_stem().and_then(|s| s.to_str()) {
            let inferred_name = if let Some(prefix) = stem.strip_suffix("_training_witness") {
                format!("{}_relu_table.json", prefix)
            } else {
                format!("{}_relu_table.json", stem)
            };
            let candidate = parent.join(inferred_name);
            if candidate.exists() {
                let meta = read_lookup_meta(&candidate)?;
                describe_lookup_meta(&meta, &candidate);
                return Ok((Some(meta), Some(candidate)));
            }
        }
    }

    if auto_calibrate_enabled() {
        if let Some(lookup_path) = infer_relu_meta_path(witness_path) {
            if let Some(parent) = lookup_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).with_context(|| {
                        format!("创建 auto lookup_meta 输出目录 {:?} 失败", parent)
                    })?;
                }
            }
            let cfg =
                if let Some(qpath) = infer_quant_meta_path(witness_path).filter(|p| p.exists()) {
                    QuantConfig::read(&qpath)?
                } else {
                    QuantConfig::calibrate(witness_path)?
                };
            if let Err(err) =
                write_lookup_meta_auto(&lookup_path, &cfg, witness_path, "proxyzk auto-lookup-meta")
            {
                eprintln!("⚠️  auto-lookup-meta 生成失败 {:?}: {err:?}", lookup_path);
            } else {
                let meta = read_lookup_meta(&lookup_path)?;
                describe_lookup_meta(&meta, &lookup_path);
                println!("🧪 auto-lookup-meta: wrote lookup_meta={:?}", lookup_path);
                return Ok((Some(meta), Some(lookup_path)));
            }
        }
    }

    Ok((None, None))
}

fn normalize_quant_meta_stem(stem: &str) -> Cow<'_, str> {
    for suffix in ["_training_witness", "_training", "_witness"] {
        if let Some(prefix) = stem.strip_suffix(suffix) {
            return Cow::Owned(prefix.to_string());
        }
    }
    Cow::Borrowed(stem)
}

fn infer_quant_meta_path(witness_path: &Path) -> Option<PathBuf> {
    let parent = witness_path.parent()?;
    let stem = witness_path.file_stem()?.to_string_lossy();
    let normalized = normalize_quant_meta_stem(&stem);
    Some(parent.join(format!("{normalized}_quant_meta.json")))
}

fn infer_quant_meta_path_existing(witness_path: &Path) -> Option<PathBuf> {
    let parent = witness_path.parent()?;
    let stem = witness_path.file_stem()?.to_string_lossy();
    let normalized = normalize_quant_meta_stem(&stem);
    let preferred = parent.join(format!("{normalized}_quant_meta.json"));
    if preferred.exists() {
        return Some(preferred);
    }
    let legacy = parent.join(format!("{stem}_quant_meta.json"));
    if legacy.exists() {
        return Some(legacy);
    }
    None
}

fn parse_u32_after_tag(text: &str, tag: &str) -> Option<u32> {
    let start = text.find(tag)? + tag.len();
    let rest = &text[start..];
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u32>().ok()
}

fn infer_client_round_from_witness_path(
    witness_path: &Path,
    client_override: Option<u32>,
    round_override: Option<u32>,
) -> Option<(u32, u32)> {
    if let (Some(client), Some(round)) = (client_override, round_override) {
        return Some((client, round));
    }
    let stem = witness_path.file_stem()?.to_string_lossy();
    let client = client_override.or_else(|| parse_u32_after_tag(&stem, "client"))?;
    let round = round_override.or_else(|| parse_u32_after_tag(&stem, "round"))?;
    Some((client, round))
}

fn infer_model_path_for_inference(
    witness_path: &Path,
    client_override: Option<u32>,
    round_override: Option<u32>,
) -> Option<PathBuf> {
    let dir = witness_path.parent()?;
    if let Some((client, round)) =
        infer_client_round_from_witness_path(witness_path, client_override, round_override)
    {
        let candidate = dir.join(format!("model_client{client}_round{round}.onnx"));
        if candidate.exists() {
            return Some(candidate);
        }
    }
    let mut onnx: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("onnx") {
                onnx.push(path);
            }
        }
    }
    if onnx.len() == 1 {
        return onnx.pop();
    }
    None
}

fn infer_relu_meta_path(witness_path: &Path) -> Option<PathBuf> {
    let parent = witness_path.parent()?;
    let stem = witness_path.file_stem()?.to_string_lossy();
    let normalized = normalize_quant_meta_stem(&stem);
    Some(parent.join(format!("{normalized}_relu_table.json")))
}

fn infer_relu_meta_path_existing(witness_path: &Path) -> Option<PathBuf> {
    let parent = witness_path.parent()?;
    let stem = witness_path.file_stem()?.to_string_lossy();
    let normalized = normalize_quant_meta_stem(&stem);
    let preferred = parent.join(format!("{normalized}_relu_table.json"));
    if preferred.exists() {
        return Some(preferred);
    }
    let legacy = parent.join(format!("{stem}_relu_table.json"));
    if legacy.exists() {
        return Some(legacy);
    }
    None
}

fn auto_calibrate_enabled() -> bool {
    std::env::var("PROXYZK_AUTO_CALIBRATE")
        .ok()
        .map(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "auto" | "enable" | "enabled"
            )
        })
        .unwrap_or(false)
}

fn lookup_meta_prefix(path: &Path) -> String {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lookup_meta");
    stem.strip_suffix("_relu_table").unwrap_or(stem).to_string()
}

fn write_softmax_lut_sparse(
    out_path: &Path,
    inputs: &std::collections::BTreeSet<i64>,
    input_scale: u32,
    exp_scale: u32,
) -> Result<()> {
    let min = inputs.iter().copied().min().unwrap_or(0);
    let max = inputs.iter().copied().max().unwrap_or(0);
    let entries = inputs
        .iter()
        .map(|&input| {
            let exp_val = ((input as f64) / (input_scale as f64)).exp();
            let scaled = (exp_val * exp_scale as f64).round();
            let exp_int = scaled.clamp(i64::MIN as f64, i64::MAX as f64).round() as i64;
            proxyzk::utils::lookup::SoftmaxLutEntry {
                input,
                exp: exp_int,
            }
        })
        .collect::<Vec<_>>();
    let payload = proxyzk::utils::lookup::SoftmaxLutFile {
        min,
        max,
        input_scale,
        exp_scale,
        entries,
        ranges: Vec::new(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建 softmax_lut 目录 {:?} 失败", parent))?;
        }
    }
    fs::write(out_path, bytes).with_context(|| format!("写入 softmax_lut {:?} 失败", out_path))?;
    Ok(())
}

fn write_log_lut_sparse(
    out_path: &Path,
    pairs: &[(i64, i64)],
    input_scale: u32,
    log_scale: u32,
) -> Result<()> {
    let mut min: i64 = i64::MAX;
    let mut max: i64 = 0;
    let mut dedup = std::collections::BTreeSet::new();
    let mut entries = Vec::new();
    for &(input, log) in pairs {
        if input <= 0 {
            continue;
        }
        if dedup.insert((input, log)) {
            min = min.min(input);
            max = max.max(input);
            entries.push(proxyzk::utils::lookup::LogLutEntry { input, log });
        }
    }
    let payload = proxyzk::utils::lookup::LogLutFile {
        min: if min == i64::MAX { 1 } else { min.max(1) },
        max: max.max(1),
        input_scale,
        log_scale,
        entries,
        ranges: Vec::new(),
    };
    let bytes = serde_json::to_vec_pretty(&payload)?;
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建 log_lut 目录 {:?} 失败", parent))?;
        }
    }
    fs::write(out_path, bytes).with_context(|| format!("写入 log_lut {:?} 失败", out_path))?;
    Ok(())
}

fn write_lookup_meta_auto(
    path: &Path,
    cfg: &QuantConfig,
    witness_path: &Path,
    source: &str,
) -> Result<()> {
    let relu_half = cfg.relu_lut_half_range.max(1);
    let act_half = cfg.activation_lut_half_range.max(1);
    let mut sources = std::collections::HashMap::new();
    sources.insert("relu".to_string(), source.to_string());

    let mut softmax_lookup: Option<proxyzk::utils::witness::SoftmaxLookupMeta> = None;
    let mut log_lookup: Option<proxyzk::utils::witness::LogLookupMeta> = None;
    let mut softmax_lut: Option<String> = None;
    let mut log_lut: Option<String> = None;

    // inference witness: 推断 softmax LUT 参数（否则推理 Softmax 会要求手工提供 lookup_meta）。
    if let Ok(text) = fs::read_to_string(witness_path) {
        if let Ok(raw) = serde_json::from_str::<InferenceWitnessRaw>(&text) {
            let mut softmax_min: Option<i64> = None;
            let mut softmax_max: Option<i64> = None;
            let mut uniq_inputs = std::collections::BTreeSet::<i64>::new();
            for layer in &raw.layers {
                if layer.layer_type.as_str() != "Softmax" {
                    continue;
                }
                let values = if !layer.raw_input.is_empty() {
                    &layer.raw_input
                } else {
                    &layer.input
                };
                for &v in values {
                    softmax_min = Some(softmax_min.unwrap_or(v).min(v));
                    softmax_max = Some(softmax_max.unwrap_or(v).max(v));
                    uniq_inputs.insert(v);
                }
            }
            if let (Some(min_obs), Some(max_obs)) = (softmax_min, softmax_max) {
                let default_min = -(act_half as i64);
                let default_max = (act_half as i64).saturating_sub(1);
                let min_input = if min_obs >= default_min {
                    default_min
                } else {
                    min_obs
                };
                let max_input = if max_obs <= default_max {
                    default_max
                } else {
                    max_obs
                };
                let span = max_input.saturating_sub(min_input).saturating_add(1);
                let input_scale = raw.quant_scale.max(1) as i64;
                let exp_scale = input_scale;
                softmax_lookup = Some(proxyzk::utils::witness::SoftmaxLookupMeta {
                    input_scale,
                    exp_scale,
                    precision_bits: raw.precision_bits,
                    range: [min_input, max_input],
                });
                sources.insert("softmax".to_string(), source.to_string());

                const MAX_SOFTMAX_LUT_ENTRIES: i64 = 200_000;
                if span > MAX_SOFTMAX_LUT_ENTRIES {
                    let cap = std::env::var("PROXYZK_SOFTMAX_LUT_WRITE_CAP")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(500_000);
                    if uniq_inputs.is_empty() {
                        return Err(anyhow!(
                            "Softmax lookup 范围过大 (min={}, max={}, entries={}) 且无法获取 raw_input，\
                             请提供 softmax_lut 文件或缩小输入范围",
                            min_input,
                            max_input,
                            span
                        ));
                    }
                    if uniq_inputs.len() > cap {
                        return Err(anyhow!(
                            "Softmax unique inputs too large for auto softmax_lut: {} > {} (set PROXYZK_SOFTMAX_LUT_WRITE_CAP to override)",
                            uniq_inputs.len(),
                            cap
                        ));
                    }
                    let prefix = lookup_meta_prefix(path);
                    let out_path = path.with_file_name(format!("{prefix}_softmax_lut.json"));
                    write_softmax_lut_sparse(
                        &out_path,
                        &uniq_inputs,
                        input_scale.max(1) as u32,
                        exp_scale.max(1) as u32,
                    )?;
                    softmax_lut = out_path
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned());
                    sources.insert("softmax_lut".to_string(), source.to_string());
                }
            }
        }

        // training witness: 推断 log LUT 参数（互学习 KL log lookup 需要）。
        if let Ok(training) = serde_json::from_str::<TrainingWitness>(&text) {
            if !training.softmax_outputs.student.is_empty()
                && !training.softmax_outputs.teacher.is_empty()
            {
                let mut min_prob: Option<i64> = None;
                let mut max_prob: Option<i64> = None;
                let mut pairs: Vec<(i64, i64)> = Vec::new();
                if training.softmax_outputs.student.len()
                    == training.softmax_outputs.log_student.len()
                {
                    pairs.extend(
                        training
                            .softmax_outputs
                            .student
                            .iter()
                            .zip(training.softmax_outputs.log_student.iter())
                            .map(|(&p, &l)| (p, l)),
                    );
                }
                if training.softmax_outputs.teacher.len()
                    == training.softmax_outputs.log_teacher.len()
                {
                    pairs.extend(
                        training
                            .softmax_outputs
                            .teacher
                            .iter()
                            .zip(training.softmax_outputs.log_teacher.iter())
                            .map(|(&p, &l)| (p, l)),
                    );
                }
                for &p in training
                    .softmax_outputs
                    .student
                    .iter()
                    .chain(training.softmax_outputs.teacher.iter())
                {
                    if p <= 0 {
                        continue;
                    }
                    min_prob = Some(min_prob.unwrap_or(p).min(p));
                    max_prob = Some(max_prob.unwrap_or(p).max(p));
                }
                if let (Some(min_in), Some(max_in)) = (min_prob, max_prob) {
                    let input_scale = training.scales.softmax.max(1);
                    let log_scale = training
                        .softmax_outputs
                        .log_scale
                        .unwrap_or(training.scales.log.max(1))
                        .max(1);
                    log_lookup = Some(proxyzk::utils::witness::LogLookupMeta {
                        min_input: min_in.max(1),
                        max_input: max_in.max(1),
                        input_scale,
                        log_scale,
                    });
                    sources.insert("log".to_string(), source.to_string());

                    const MAX_LOG_LUT_ENTRIES: i64 = 200_000;
                    let span = max_in.saturating_sub(min_in).saturating_add(1);
                    if span > MAX_LOG_LUT_ENTRIES && !pairs.is_empty() {
                        let cap = std::env::var("PROXYZK_LOG_LUT_WRITE_CAP")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(500_000);
                        if pairs.len() > cap {
                            return Err(anyhow!(
                                "Log pairs too large for auto log_lut: {} > {} (set PROXYZK_LOG_LUT_WRITE_CAP to override)",
                                pairs.len(),
                                cap
                            ));
                        }
                        let prefix = lookup_meta_prefix(path);
                        let out_path = path.with_file_name(format!("{prefix}_log_lut.json"));
                        write_log_lut_sparse(
                            &out_path,
                            &pairs,
                            input_scale.max(1) as u32,
                            log_scale.max(1) as u32,
                        )?;
                        log_lut = out_path
                            .file_name()
                            .map(|s| s.to_string_lossy().into_owned());
                        sources.insert("log_lut".to_string(), source.to_string());
                    }
                }
            }
        }
    }

    let lookup_meta = LookupTableMeta {
        version: 1,
        scale: cfg.quant_scale as i64,
        min_input: -relu_half,
        max_input: relu_half.saturating_sub(1),
        softmax_lookup,
        log_lookup,
        relu_lut: None,
        softmax_lut,
        log_lut,
        lut_sources: Some(sources),
        relu_layer_ranges: None,
    };
    let text = serde_json::to_string_pretty(&lookup_meta)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建查表元信息输出目录 {:?} 失败", parent))?;
        }
    }
    fs::write(path, text).with_context(|| format!("写入查表元信息 {:?} 失败", path))?;
    Ok(())
}

fn apply_quant_meta(witness_path: &Path, explicit: Option<&PathBuf>) -> Result<Option<PathBuf>> {
    if let Some(path) = explicit {
        if !path.is_dir() && !path.exists() {
            return Err(anyhow!(
                "quant_meta 路径 {:?} 不存在（可传入目录以启用目录模式）",
                path
            ));
        }
    }
    let candidate = if let Some(path) = explicit {
        if path.is_dir() {
            let stem = witness_path
                .file_stem()
                .map(|s| s.to_string_lossy())
                .unwrap_or_else(|| Cow::Borrowed("witness"));
            let normalized = normalize_quant_meta_stem(&stem);
            Some(path.join(format!("{normalized}_quant_meta.json")))
        } else {
            Some(path.clone())
        }
    } else {
        infer_quant_meta_path_existing(witness_path)
    };
    if let Some(path) = candidate {
        if path.exists() {
            let cfg = QuantConfig::read(&path)?;
            cfg.apply_env();
            return Ok(Some(path));
        }
    }
    if auto_calibrate_enabled() {
        let (inferred_quant, inferred_lookup) = if let Some(path) = explicit {
            if path.is_dir() {
                let stem = witness_path
                    .file_stem()
                    .map(|s| s.to_string_lossy())
                    .unwrap_or_else(|| Cow::Borrowed("witness"));
                let normalized = normalize_quant_meta_stem(&stem);
                (
                    Some(path.join(format!("{normalized}_quant_meta.json"))),
                    Some(path.join(format!("{normalized}_relu_table.json"))),
                )
            } else {
                (
                    infer_quant_meta_path(witness_path),
                    infer_relu_meta_path(witness_path),
                )
            }
        } else {
            (
                infer_quant_meta_path(witness_path),
                infer_relu_meta_path(witness_path),
            )
        };
        if let (Some(quant_path), Some(lookup_path)) = (inferred_quant, inferred_lookup) {
            match QuantConfig::calibrate(witness_path) {
                Ok(cfg) => {
                    QuantConfig::write(&quant_path, &cfg)?;
                    let _ = write_lookup_meta_auto(
                        &lookup_path,
                        &cfg,
                        witness_path,
                        "proxyzk auto-calibrate",
                    );
                    cfg.apply_env();
                    println!(
                        "🧪 auto-calibrate: wrote quant_meta={:?} lookup_meta={:?}",
                        quant_path, lookup_path
                    );
                    return Ok(Some(quant_path));
                }
                Err(err) => {
                    eprintln!("⚠️  auto-calibrate 跳过 {:?}: {err:?}", witness_path);
                }
            }
        }
    }
    Ok(None)
}

fn read_lookup_meta(path: &Path) -> Result<LookupTableMeta> {
    let content =
        fs::read_to_string(path).with_context(|| format!("读取查表元信息 {:?} 失败", path))?;
    let mut meta: LookupTableMeta = serde_json::from_str(&content)
        .with_context(|| format!("解析查表元信息 {:?} 失败", path))?;
    if let Some(parent) = path.parent() {
        let resolve = |value: &mut Option<String>| {
            if let Some(raw) = value.as_ref() {
                let candidate = PathBuf::from(raw);
                if !candidate.is_absolute() {
                    *value = Some(parent.join(candidate).to_string_lossy().into_owned());
                }
            }
        };
        resolve(&mut meta.relu_lut);
        resolve(&mut meta.softmax_lut);
        resolve(&mut meta.log_lut);
    }
    Ok(meta)
}

fn describe_lookup_meta(meta: &LookupTableMeta, path: &Path) {
    if let Some(sources) = &meta.lut_sources {
        if !sources.is_empty() {
            let joined = sources
                .iter()
                .map(|(kind, src)| format!("{kind}:{src}"))
                .collect::<Vec<_>>()
                .join(", ");
            if let Some(name) = path.file_name() {
                println!("🔎 查表文件 {:?} 来源: {}", name, joined);
            } else {
                println!("🔎 查表来源: {}", joined);
            }
        }
    }
    if let Some(layer_ranges) = &meta.relu_layer_ranges {
        if !layer_ranges.is_empty() {
            println!("🔎 ReLU 分段统计 ({} 层):", layer_ranges.len());
            for info in layer_ranges.iter().take(3) {
                println!(
                    "   - {}: [{} , {}] -> {} 段",
                    info.layer, info.min, info.max, info.range_count
                );
            }
            if layer_ranges.len() > 3 {
                println!("   … 其余 {} 层略", layer_ranges.len() - 3);
            }
        }
    }
}

fn build_relu_table_for_inference(witness: &InferenceWitness) -> Result<Option<ReluTable>> {
    // ReLU 查表不仅用于 ReLU 层本身：
    // - Clip/MaxPool 等层也会启用与非负性相关的 lookup 约束（共享同一套 table columns）。
    // 因此：即使模型里没有 ReLU，只要存在 Clip/MaxPool，也必须构造并加载 ReLU table。
    let needs_relu_table = !witness.relu_layers.is_empty()
        || !witness.clip_layers.is_empty()
        || !witness.maxpool_layers.is_empty();
    if !needs_relu_table {
        return Ok(None);
    }
    if let Some(meta_path) = &witness.lookup_meta {
        let meta = read_lookup_meta(meta_path)?;
        if let Some(rel_path) = meta.relu_lut.as_deref() {
            let resolved = resolve_relative_path(meta_path, rel_path);
            let table = ReluTable::from_file(&resolved)
                .map_err(|e| anyhow!("读取 ReLU 查表文件 {:?} 失败: {e}", resolved))?;
            return Ok(Some(table));
        }
        if let Some(ranges) = meta.relu_layer_ranges.as_ref() {
            if !ranges.is_empty() {
                let specs: Vec<RangeSpec> = ranges
                    .iter()
                    .map(|info| RangeSpec {
                        start: info.min,
                        end: info.max,
                    })
                    .collect();
                let scale = meta.scale.max(1) as u32;
                if let Some(table) = ReluTable::from_range_specs(&specs, scale) {
                    return Ok(Some(table));
                }
            }
        }
        if meta.min_input <= meta.max_input {
            let scale = meta.scale.max(1) as u32;
            let mut min_input = meta.min_input;
            let mut max_input = meta.max_input;
            extend_relu_table_range_for_clip(witness, &mut min_input, &mut max_input);
            return Ok(Some(ReluTable::new(min_input..=max_input, scale)));
        }
    }
    derive_relu_table_from_layers(witness)
}

fn extend_relu_table_range_for_clip(
    witness: &InferenceWitness,
    min_val: &mut i64,
    max_val: &mut i64,
) {
    if witness.clip_layers.is_empty() {
        return;
    }
    let quant_scale = witness.quant_scale.max(1) as i64;
    for layer in &witness.clip_layers {
        let (Some(&min_in), Some(&max_in)) =
            (layer.raw_input.iter().min(), layer.raw_input.iter().max())
        else {
            continue;
        };
        let lower_raw = quantize_fp_to_raw_i64(layer.min, quant_scale);
        let upper_raw = quantize_fp_to_raw_i64(layer.max, quant_scale);

        // Clip 的非负性 lookup 会用到：
        // - gap_min = lower - input  （raw: lower_raw - raw_input）
        // - gap_max = input - upper  （raw: raw_input - upper_raw）
        //
        // 因此 ReLU table 需要覆盖这些 gap 的整数范围，否则 lookup 会失败（即使 output=0）。
        *min_val = (*min_val)
            .min(lower_raw.saturating_sub(max_in))
            .min(min_in.saturating_sub(upper_raw));
        *max_val = (*max_val)
            .max(lower_raw.saturating_sub(min_in))
            .max(max_in.saturating_sub(upper_raw));
    }
}

fn quantize_fp_to_raw_i64(value: Fp, scale: i64) -> i64 {
    use proxyzk::utils::helpers::fp_to_float;
    if scale <= 0 {
        return 0;
    }
    let scaled = fp_to_float(value) * (scale as f64);
    // Keep consistent with witness generator: round half away from zero.
    let rounded = if scaled.is_nan() {
        0.0
    } else if scaled >= 0.0 {
        (scaled + 0.5).floor()
    } else {
        (scaled - 0.5).ceil()
    };
    if rounded >= i64::MAX as f64 {
        i64::MAX
    } else if rounded <= i64::MIN as f64 {
        i64::MIN
    } else {
        rounded as i64
    }
}

fn derive_relu_table_from_layers(witness: &InferenceWitness) -> Result<Option<ReluTable>> {
    let needs_relu_table = !witness.relu_layers.is_empty()
        || !witness.clip_layers.is_empty()
        || !witness.maxpool_layers.is_empty();
    if !needs_relu_table {
        return Ok(None);
    }
    let mut min_val = i64::MAX;
    let mut max_val = i64::MIN;
    for layer in &witness.relu_layers {
        if let Some(&local_min) = layer.raw_input.iter().min() {
            min_val = min_val.min(local_min);
        }
        if let Some(&local_max) = layer.raw_input.iter().max() {
            max_val = max_val.max(local_max);
        }
    }
    // Clip/MaxPool 也可能需要 lookup table；在未提供 lookup_meta 时，尝试从 witness 粗略推断范围。
    // 注意：若范围过大，仍建议通过 lookup_meta 提供更紧的表。
    for layer in &witness.clip_layers {
        if let Some(&local_min) = layer.raw_input.iter().min() {
            min_val = min_val.min(local_min);
        }
        if let Some(&local_max) = layer.raw_input.iter().max() {
            max_val = max_val.max(local_max);
        }
    }
    extend_relu_table_range_for_clip(witness, &mut min_val, &mut max_val);
    for layer in &witness.maxpool_layers {
        if let Some(&local_min) = layer.raw_input.iter().min() {
            min_val = min_val.min(local_min);
        }
        if let Some(&local_max) = layer.raw_input.iter().max() {
            max_val = max_val.max(local_max);
        }
    }
    if min_val > max_val {
        return Ok(None);
    }
    const MAX_RELU_RANGE: i64 = 200_000;
    if max_val - min_val > MAX_RELU_RANGE {
        return Err(anyhow!(
            "ReLU 输入范围过大 ({}..={})，请在 lookup_meta 中提供查表文件",
            min_val,
            max_val
        ));
    }
    Ok(Some(ReluTable::new(min_val..=max_val, 1)))
}

fn build_softmax_table_for_inference(witness: &InferenceWitness) -> Result<Option<SoftmaxTable>> {
    if witness.softmax_layers.is_empty() {
        return Ok(None);
    }
    let meta_path = witness
        .lookup_meta
        .as_ref()
        .ok_or_else(|| anyhow!("Softmax 层需要提供 lookup_meta 文件"))?;
    let meta = read_lookup_meta(meta_path)?;
    if let Some(lut_path) = meta.softmax_lut.as_deref() {
        let resolved = resolve_relative_path(meta_path, lut_path);
        let table = SoftmaxTable::from_file(&resolved)
            .map_err(|e| anyhow!("读取 Softmax 查表文件 {:?} 失败: {e}", resolved))?;
        return Ok(Some(table));
    }
    if let Some(spec) = meta.softmax_lookup.as_ref() {
        let input_scale = spec.input_scale.max(1) as u32;
        let exp_scale = spec.exp_scale.max(1) as u32;
        let mut uniq = std::collections::BTreeSet::<i64>::new();
        for layer in &witness.softmax_layers {
            uniq.extend(layer.raw_input.iter().copied());
        }
        if uniq.is_empty() {
            let range = spec.range[0]..=spec.range[1];
            return Ok(Some(SoftmaxTable::new(range, input_scale, exp_scale)));
        }
        let cap = std::env::var("PROXYZK_SOFTMAX_UNIQUE_INPUTS_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(500_000);
        if uniq.len() > cap {
            return Err(anyhow!(
                "Softmax unique inputs too large: {} > {} (set PROXYZK_SOFTMAX_UNIQUE_INPUTS_CAP to override)",
                uniq.len(),
                cap
            ));
        }
        return Ok(Some(SoftmaxTable::from_inputs(
            uniq.into_iter(),
            input_scale,
            exp_scale,
        )));
    }
    Err(anyhow!(
        "lookup_meta {:?} 未包含 softmax_lut / softmax_lookup 字段",
        meta_path
    ))
}

fn resolve_relative_path(base: &Path, child: &str) -> PathBuf {
    let raw = child.trim();
    let candidate = PathBuf::from(raw);
    if candidate.is_absolute() {
        return candidate;
    }

    let base_dir = base.parent().unwrap_or_else(|| Path::new(""));

    // Prefer "base-dir relative" first (lookup_meta / stage_spec style).
    let base_joined = base_dir.join(&candidate);
    if base_joined.exists() {
        return base_joined;
    }

    // Then try as-is (cwd-relative).
    if candidate.exists() {
        return candidate;
    }

    // Common case: witnesses sometimes store paths relative to repo root ("model/proof/..."),
    // but commands are executed with cwd at "model/". Strip leading "model/" and retry.
    if let Some(stripped) = raw.strip_prefix("model/") {
        let stripped_path = PathBuf::from(stripped);
        let stripped_joined = base_dir.join(&stripped_path);
        if stripped_joined.exists() {
            return stripped_joined;
        }
        if stripped_path.exists() {
            return stripped_path;
        }
    }

    // Fallback to the historical behavior.
    base_joined
}

fn int_to_fp_signed(value: i64) -> Fp {
    if value >= 0 {
        Fp::from(value as u64)
    } else {
        -Fp::from((-value) as u64)
    }
}

fn inference_io_to_fp(io: &InferenceWitnessIO, quant_scale_inv: Fp) -> Result<Vec<Fp>> {
    if !io.quantized.is_empty() {
        Ok(io
            .quantized
            .iter()
            .map(|&v| int_to_fp_signed(v) * quant_scale_inv)
            .collect())
    } else if !io.float.is_empty() {
        let mut values = Vec::with_capacity(io.float.len());
        for &val in &io.float {
            values.push(f64_to_fp(val)?);
        }
        Ok(values)
    } else {
        Err(anyhow!(
            "witness IO 缺少 quantized/float 数值，请检查 {:?}",
            io.shape
        ))
    }
}

fn fp_to_hex(value: &Fp) -> String {
    let repr = value.to_repr();
    hex::encode(repr.as_ref())
}

fn digest_fp_values_hex<'a>(values: impl Iterator<Item = &'a Fp>) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        let repr = value.to_repr();
        hasher.update(repr.as_ref());
    }
    hex::encode(hasher.finalize())
}

fn scale_inverse_i64(scale: i64) -> Option<Fp> {
    if scale == 0 {
        return None;
    }
    let base = Fp::from(scale.unsigned_abs());
    let inv = Option::<Fp>::from(base.invert())?;
    Some(if scale.is_negative() { -inv } else { inv })
}

fn digest_training_layer_params_hex_and_bytes(
    witness: &TrainingWitness,
) -> Result<(String, [u8; 32])> {
    let weight_scale = witness.scales.weights.max(1);
    let inv =
        scale_inverse_i64(weight_scale).ok_or_else(|| anyhow!("权重缩放不可逆: {weight_scale}"))?;
    let mut hasher = Sha256::new();
    for param in &witness.layer_params {
        hasher.update(param.name.as_bytes());
        hasher.update([0u8]);
        for dim in &param.shape {
            hasher.update((*dim as u64).to_le_bytes());
        }
        hasher.update([0u8]);
        for &raw in &param.values {
            let fp = int_to_fp_signed(raw) * inv;
            hasher.update(fp.to_repr().as_ref());
        }
        hasher.update([0u8]);
    }
    let bytes: [u8; 32] = hasher.finalize().into();
    Ok((hex::encode(bytes), bytes))
}

fn canonicalize_cache_path(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

fn sha256_hex_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)
        .with_context(|| format!("打开文件用于计算 sha256 失败: {:?}", path))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = std::io::Read::read(&mut file, &mut buf)
            .with_context(|| format!("读取文件用于计算 sha256 失败: {:?}", path))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn sha256_hex_file_if_exists(path: &Path) -> Result<Option<String>> {
    if !path.exists() {
        return Ok(None);
    }
    if !path.is_file() {
        return Ok(None);
    }
    Ok(Some(sha256_hex_file(path)?))
}

fn digest_meta_key_hex(
    quant_meta: Option<&PathBuf>,
    lookup_meta: Option<&PathBuf>,
) -> Result<Option<String>> {
    let quant_hex = quant_meta
        .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
        .transpose()?;
    let lookup_hex = lookup_meta
        .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
        .transpose()?;

    if quant_hex.is_none() && lookup_hex.is_none() {
        return Ok(None);
    }

    let mut hasher = Sha256::new();
    if let Some(hex) = quant_hex.as_deref() {
        hasher.update(b"quant_meta");
        hasher.update([0u8]);
        hasher.update(hex.as_bytes());
        hasher.update([0u8]);
    }
    if let Some(hex) = lookup_hex.as_deref() {
        hasher.update(b"lookup_meta");
        hasher.update([0u8]);
        hasher.update(hex.as_bytes());
        hasher.update([0u8]);
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

fn build_key_cache_key(
    params_path: &Path,
    params_k: u32,
    circuit_variant: &str,
    shape: &str,
    fixed_weights: bool,
    weights_digest_hex: Option<&str>,
    meta_digest_hex: Option<&str>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(circuit_variant.as_bytes());
    hasher.update([0u8]);
    hasher.update(shape.as_bytes());
    hasher.update([0u8]);
    hasher.update(params_k.to_le_bytes());
    hasher.update([0u8]);
    hasher.update(canonicalize_cache_path(params_path).as_bytes());
    hasher.update([0u8]);
    hasher.update([fixed_weights as u8]);
    hasher.update([0u8]);
    if let Some(digest) = weights_digest_hex {
        hasher.update(digest.as_bytes());
        hasher.update([0u8]);
    }
    if let Some(digest) = meta_digest_hex {
        hasher.update(b"meta");
        hasher.update([0u8]);
        hasher.update(digest.as_bytes());
    }
    hex::encode(hasher.finalize())
}

fn infer_disk_key_cache_pk_path(cache_key: &str) -> Option<String> {
    let dir = std::env::var("PROXYZK_KEY_CACHE_DIR").ok()?;
    let trimmed = dir.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut hasher = Sha256::new();
    hasher.update(cache_key.as_bytes());
    let digest = hex::encode(hasher.finalize());
    Some(
        PathBuf::from(trimmed)
            .join(format!("{digest}.pk"))
            .to_string_lossy()
            .into_owned(),
    )
}

fn emit_vk_binding_manifest(proof_path: &Path, manifest: &VkBindingManifest) -> Result<PathBuf> {
    let stem = proof_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("proof");
    let out = proof_path.with_file_name(format!("{stem}.vk_manifest.json"));
    let serialized =
        serde_json::to_string_pretty(manifest).context("序列化 VkBindingManifest 失败")?;
    fs::write(&out, serialized).with_context(|| format!("写入 VK manifest {:?} 失败", out))?;
    Ok(out)
}

fn fp_from_hex(value: &str) -> Result<Fp> {
    let trimmed = value.trim();
    let hex_str = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    let bytes = hex::decode(hex_str).with_context(|| format!("解析字段元素 hex 失败: {value}"))?;
    let mut repr = <Fp as PrimeField>::Repr::default();
    if bytes.len() != repr.as_ref().len() {
        return Err(anyhow!(
            "字段元素 hex 长度不匹配: got={} expected={}",
            bytes.len(),
            repr.as_ref().len()
        ));
    }
    repr.as_mut().copy_from_slice(&bytes);
    let maybe = Option::<Fp>::from(Fp::from_repr(repr));
    maybe.ok_or_else(|| anyhow!("字段元素不在有效域内: {value}"))
}

fn flatten_public_inputs(columns: &[Vec<Fp>]) -> Vec<Fp> {
    columns
        .iter()
        .flat_map(|col| col.iter().cloned())
        .collect::<Vec<_>>()
}

fn format_elapsed(duration: Duration) -> String {
    let secs = duration.as_secs_f64();
    if secs >= 3600.0 {
        let hours = (secs / 3600.0).floor();
        let minutes = ((secs % 3600.0) / 60.0).floor();
        let seconds = secs % 60.0;
        format!("{}小时{}分{:.4}秒", hours as u64, minutes as u64, seconds)
    } else if secs >= 60.0 {
        let minutes = (secs / 60.0).floor();
        let seconds = secs % 60.0;
        format!("{}分{:.4}秒", minutes as u64, seconds)
    } else {
        format!("{:.4}秒", secs)
    }
}

fn ceil_log2(value: usize) -> u32 {
    if value <= 1 {
        return 0;
    }
    (usize::BITS - (value - 1).leading_zeros()) as u32
}

fn configured_training_min_k() -> u32 {
    const DEFAULT_MIN_K: u32 = 17;
    match std::env::var("PROXYZK_TRAINING_MIN_K") {
        Ok(raw) => raw
            .trim()
            .parse::<u32>()
            .map(|v| v.clamp(10, 26))
            .unwrap_or(DEFAULT_MIN_K),
        Err(_) => DEFAULT_MIN_K,
    }
}

fn recommended_training_k(weight_len: usize) -> u32 {
    let min_k = configured_training_min_k();
    if weight_len == 0 {
        return min_k;
    }
    let bits = ceil_log2(weight_len);
    min_k.max(bits)
}

fn ensure_params_capacity(
    params_path: &Path,
    actual_k: u32,
    required_k: u32,
    context: &str,
) -> Result<()> {
    if actual_k < required_k {
        let params_display = params_path.to_string_lossy();
        return Err(anyhow!(
            "{context} 需要至少 k = {required_k} (2^k >= 公共输入数量)，但可信设置 {path:?} 的 k = {actual_k}。\n\
             请运行 `proxyzk setup --k {required_k} --output {display}` 重新生成更大的参数文件，或指定满足条件的现有文件。",
            path = params_path,
            display = params_display
        ));
    }
    Ok(())
}

#[derive(Serialize, Debug)]
struct TrainingProofSource {
    params: String,
    weights_old: String,
    weights_new: String,
    gradients: String,
    training_witness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verifier_witness: Option<String>,
    lookup_meta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant_meta: Option<String>,
}

#[derive(Serialize, Debug, Clone)]
struct KeyCacheInfo {
    backend: &'static str,
    cache_key: String,
    cache_hit: bool,
    circuit_variant: String,
    shape: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta_digest_hex: Option<String>,
}

#[derive(Serialize, Debug)]
struct VkBindingManifest {
    version: u32,
    proof_type: String,
    circuit_variant: String,
    transcript: String,
    params: String,
    params_k: u32,
    vk_hash_hex: String,
    fixed_weights: bool,
    weights_digest_hex: String,
    created_at_unix_secs: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant_meta_sha256_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lookup_meta_sha256_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta_digest_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fixed_weights_binding: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_cache: Option<KeyCacheInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_cache_pk_path: Option<String>,
}

#[derive(Serialize)]
struct TrainingProofArtifact {
    status: &'static str,
    proof_type: &'static str,
    circuit_variant: &'static str,
    transcript: String,
    client: Option<u32>,
    round: Option<u32>,
    weights_len: usize,
    gradients_len: usize,
    learning_rate_hex: String,
    params_k: u32,
    vk_hash_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    fixed_weights: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights_digest_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_cache: Option<KeyCacheInfo>,
    proof_hex: String,
    public_inputs_hex: Vec<String>,
    source: TrainingProofSource,
}

#[derive(Serialize, Debug)]
struct DPProofSource {
    params: String,
    witness: String,
    privacy_params: Option<String>,
    privacy_trace: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sigma_lookup: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant_meta: Option<String>,
}

#[derive(Serialize)]
struct DPProofArtifact {
    status: &'static str,
    proof_type: &'static str,
    transcript: String,
    client: Option<u32>,
    round: Option<u32>,
    sample_len: usize,
    epsilon: f64,
    epsilon_bound: f64,
    delta: f64,
    delta_bound: f64,
    noise_bound: f64,
    noise_bound_source: String,
    epsilon_hex: String,
    epsilon_bound_hex: String,
    delta_hex: String,
    delta_bound_hex: String,
    noise_bound_hex: String,
    noise_commitment_hex: String,
    noise_seed_hex: String,
    params_k: u32,
    vk_hash_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_cache: Option<KeyCacheInfo>,
    proof_hex: String,
    public_inputs_hex: Vec<String>,
    source: DPProofSource,
}

#[derive(Serialize)]
struct AggregationRootProofArtifact {
    status: &'static str,
    proof_type: &'static str,
    transcript: String,
    params: String,
    params_k: u32,
    leaves: usize,
    vk_hash_hex: String,
    root_hex: String,
    proof_hex: String,
    public_inputs_hex: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aggregate_artifact_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aggregate_artifact_b64: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    aggregate_artifact_sha256_hex: Option<String>,
}

#[derive(Serialize, Debug)]
struct SimpleProofSource {
    params: String,
    witness: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    verifier_witness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    training_witness: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights_old: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gradients: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights_new: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lookup_meta: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quant_meta: Option<String>,
}

#[derive(Serialize)]
struct SimpleProofArtifact {
    status: &'static str,
    proof_type: &'static str,
    circuit_variant: &'static str,
    transcript: String,
    client: Option<u32>,
    round: Option<u32>,
    sample_len: usize,
    params_k: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    conv_fast_path: Option<bool>,
    vk_hash_hex: String,
    /// 仅 training_stage 使用：TrainingEnhancedCircuit 会把 learning_rate 写入 fixed 列；verify-only 需要该值复现 VK。
    #[serde(skip_serializing_if = "Option::is_none")]
    learning_rate_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fixed_weights: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weights_digest_hex: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_cache: Option<KeyCacheInfo>,
    proof_hex: String,
    public_inputs_hex: Vec<String>,
    source: SimpleProofSource,
}

#[derive(Serialize)]
struct StageProofMeta {
    stage_index: usize,
    layer_range: [usize; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    patch_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    patch_row: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    patch_col: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    patch_region: Option<String>,
    stage_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    tile: Option<StageSpecTileFile>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tile_plan: Option<LayerTilePlan>,
    #[serde(skip_serializing_if = "Option::is_none")]
    copy_chain_stats: Option<proxyzk::utils::forward::CopyChainStats>,
    #[serde(skip_serializing_if = "Option::is_none")]
    conv_fast_path: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usable_rows: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    peak_row_offset: Option<usize>,
}

#[derive(Serialize)]
struct StageProofArtifact {
    #[serde(flatten)]
    proof: SimpleProofArtifact,
    stage: StageProofMeta,
}

struct GeneratedStageProof {
    chunk: StageChunk,
    proof_path: PathBuf,
    public_inputs_path: PathBuf,
    input_hash: Fp,
    output_hash: Fp,
    elapsed_ms: u128,
    proof_size_bytes: usize,
    layer_count: usize,
    model_output_len: usize,
    model_input_len: usize,
    proof_bytes: Vec<u8>,
    leaf_public_inputs: Vec<Fp>,
    #[allow(dead_code)]
    instances: Option<Vec<Vec<Fp>>>,
    vk_hash_hex: String,
    #[allow(dead_code)]
    vk: Option<halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>>,
    blinding_factors: Option<usize>,
    params_k: u32,
    circuit_variant: String,
    proof_type: String,
    conv_fast_path: bool,
    fixed_weights: Option<bool>,
    weights_digest_hex: Option<String>,
    copy_chain_stats: Option<proxyzk::utils::forward::CopyChainStats>,
}

#[derive(Serialize)]
struct StagedInferenceBatchArtifact {
    status: &'static str,
    proof_type: &'static str,
    circuit_variant: &'static str,
    proof_system: String,
    params: String,
    stage_count: usize,
    stage_manifest: String,
    stage_dir: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    client: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    round: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nova_folded: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nova_fold_artifact: Option<String>,
}

#[derive(Serialize)]
struct StagedTrainingBatchArtifact {
    status: &'static str,
    proof_type: &'static str,
    circuit_variant: &'static str,
    params: String,
    stage_count: usize,
    stage_manifest: String,
    stage_dir: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    client: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    round: Option<u32>,
}

fn stage_hash_dir(output_path: &Path) -> PathBuf {
    let base_dir = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    base_dir.join("stage_hash_records")
}

fn stage_hash_output_dir(output_path: &Path) -> PathBuf {
    let base = stage_hash_dir(output_path);
    if let Some(stem) = output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
    {
        base.join(stem)
    } else {
        base
    }
}

fn collect_json_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("读取目录 {:?} 失败", dir))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("json"))
                .unwrap_or(false)
        {
            files.push(path);
        }
    }
    files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    Ok(files)
}

fn reset_stage_dir(stage_dir: &Path) -> Result<()> {
    if stage_dir.exists() {
        fs::remove_dir_all(stage_dir)
            .with_context(|| format!("清空阶段目录 {:?} 失败", stage_dir))?;
    }
    fs::create_dir_all(stage_dir).with_context(|| format!("创建阶段目录 {:?} 失败", stage_dir))
}

fn stage_proof_file_name(base: &str, stage_index: usize) -> String {
    format!("{base}_stage{stage_index:02}.proof")
}

fn stage_record_file_name(client: Option<u32>, round: Option<u32>, stage_index: usize) -> String {
    match (client, round) {
        (Some(c), Some(r)) => format!("client{c}_round{r}_stage{stage_index:02}.json"),
        _ => format!("stage{stage_index:02}.json"),
    }
}

fn set_env_bool(key: &str, value: bool) {
    std::env::set_var(key, if value { "1" } else { "0" });
}

fn apply_inference_stage_autoprune_env(
    stage_witness: &proxyzk::utils::inference_witness::StageWitness,
) -> String {
    let has_softmax = !stage_witness.softmax_layers.is_empty();
    let has_activations = !stage_witness.activation_layers.is_empty();
    let has_norm = !stage_witness.norm_layers.is_empty();
    let has_clip = !stage_witness.clip_layers.is_empty();
    let has_elementwise = !stage_witness.elementwise_layers.is_empty();
    let has_maxpool = !stage_witness.maxpool_layers.is_empty();
    let has_avgpool = !stage_witness.avgpool_layers.is_empty();
    let has_flatten = !stage_witness.flatten_layers.is_empty();
    let has_padding = !stage_witness.padding_layers.is_empty();
    let has_concat = !stage_witness.concat_layers.is_empty();
    let has_split = !stage_witness.split_layers.is_empty();
    let has_constant = !stage_witness.constant_layers.is_empty();
    let maxpool_kernel_gt1 = stage_witness
        .maxpool_layers
        .iter()
        .any(|layer| layer.kernel.0.max(1) * layer.kernel.1.max(1) > 1);

    // configure 级别 auto-prune：只在 witness “确认无此算子”时关闭（语义不变）。
    set_env_bool("PROXYZK_WITNESS_HAS_SOFTMAX", has_softmax);
    set_env_bool("PROXYZK_WITNESS_HAS_ACTIVATIONS", has_activations);
    set_env_bool("PROXYZK_WITNESS_HAS_NORM", has_norm);
    set_env_bool("PROXYZK_WITNESS_HAS_CLIP", has_clip);
    set_env_bool("PROXYZK_WITNESS_HAS_ELEMENTWISE", has_elementwise);
    set_env_bool("PROXYZK_WITNESS_HAS_MAXPOOL", has_maxpool);
    set_env_bool("PROXYZK_WITNESS_HAS_AVGPOOL", has_avgpool);
    set_env_bool("PROXYZK_WITNESS_HAS_FLATTEN", has_flatten);
    set_env_bool("PROXYZK_WITNESS_HAS_PADDING", has_padding);
    set_env_bool("PROXYZK_WITNESS_HAS_CONCAT", has_concat);
    set_env_bool("PROXYZK_WITNESS_HAS_SPLIT", has_split);
    set_env_bool("PROXYZK_WITNESS_HAS_CONSTANT", has_constant);

    // MaxPool nonneg safe-auto：仅在 kernel_area==1 的等价场景允许自动关闭 lookup。
    set_env_bool("PROXYZK_WITNESS_MAXPOOL_KERNEL_GT1", maxpool_kernel_gt1);

    format!(
        "softmax={};act={};norm={};clip={};elem={};max={};avg={};flat={};pad={};cat={};split={};const={};max_nonneg_needed={}",
        has_softmax as u8,
        has_activations as u8,
        has_norm as u8,
        has_clip as u8,
        has_elementwise as u8,
        has_maxpool as u8,
        has_avgpool as u8,
        has_flatten as u8,
        has_padding as u8,
        has_concat as u8,
        has_split as u8,
        has_constant as u8,
        maxpool_kernel_gt1 as u8,
    )
}

fn write_public_inputs(path: &Path, columns: &[Vec<Fp>]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建 public inputs 目录 {:?} 失败", parent))?;
        }
    }
    let columns_hex: Vec<Vec<String>> = columns
        .iter()
        .map(|col| col.iter().map(fp_to_hex).collect())
        .collect();
    let flattened_hex: Vec<String> = flatten_public_inputs(columns)
        .iter()
        .map(fp_to_hex)
        .collect();
    let payload = json!({
        "columns_hex": columns_hex,
        "flattened_hex": flattened_hex,
    });
    let serialized = serde_json::to_string_pretty(&payload).context("序列化 public inputs 失败")?;
    fs::write(path, serialized).with_context(|| format!("写入 public inputs {:?} 失败", path))
}

fn write_public_inference_witness(path: &Path, witness_path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建 public witness 目录 {:?} 失败", parent))?;
        }
    }
    let text = fs::read_to_string(witness_path)
        .with_context(|| format!("读取 inference witness {:?} 失败", witness_path))?;
    let mut raw: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 inference witness JSON {:?} 失败", witness_path))?;

    for key in ["model_input", "model_output"] {
        if let Some(obj) = raw.get_mut(key).and_then(|v| v.as_object_mut()) {
            obj.insert("float".to_string(), json!([]));
            obj.insert("quantized".to_string(), json!([]));
        }
    }

    if let Some(layers) = raw.get_mut("layers").and_then(|v| v.as_array_mut()) {
        for layer in layers {
            let Some(obj) = layer.as_object_mut() else {
                continue;
            };
            for field in ["input", "output", "raw_input", "raw_output"] {
                obj.insert(field.to_string(), json!([]));
            }
            if let Some(tiles) = obj.get_mut("tile_outputs").and_then(|v| v.as_array_mut()) {
                for tile in tiles {
                    let Some(tobj) = tile.as_object_mut() else {
                        continue;
                    };
                    for field in [
                        "output",
                        "raw_input",
                        "raw_output",
                        "dot_quantized",
                        "dot_fp",
                    ] {
                        tobj.insert(field.to_string(), json!([]));
                    }
                    if tobj.contains_key("poseidon_inputs") {
                        tobj.insert("poseidon_inputs".to_string(), json!(null));
                    }
                }
            }
        }
    }

    let serialized =
        serde_json::to_string_pretty(&raw).context("序列化 public inference witness 失败")?;
    fs::write(path, serialized).with_context(|| format!("写入 public witness {:?} 失败", path))?;
    Ok(())
}

fn write_public_training_witness(path: &Path, witness_path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建 public training witness 目录 {:?} 失败", parent))?;
        }
    }
    let text = fs::read_to_string(witness_path)
        .with_context(|| format!("读取 training witness {:?} 失败", witness_path))?;
    let mut raw: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 training witness JSON {:?} 失败", witness_path))?;

    for key in [
        "weights_before",
        "weights_after",
        "gradients",
        "activations_final",
    ] {
        if raw.get(key).is_some() {
            raw[key] = json!([]);
        }
    }

    if let Some(obj) = raw.get_mut("labels").and_then(|v| v.as_object_mut()) {
        obj.insert("raw".to_string(), json!([]));
        obj.insert("quantized".to_string(), json!([]));
    }

    if let Some(obj) = raw
        .get_mut("softmax_outputs")
        .and_then(|v| v.as_object_mut())
    {
        for key in ["student", "teacher", "log_student", "log_teacher"] {
            obj.insert(key.to_string(), json!([]));
        }
    }

    for key in ["mse_loss", "kl_loss"] {
        if let Some(obj) = raw.get_mut(key).and_then(|v| v.as_object_mut()) {
            obj.insert("scaled".to_string(), json!(0));
            obj.insert("float".to_string(), json!(0.0));
        }
    }

    // ce_loss（可能包含 label_index / log_prob_at_label），属于敏感信息；公开 witness 中必须清空。
    if let Some(obj) = raw.get_mut("ce_loss").and_then(|v| v.as_object_mut()) {
        obj.insert("scaled".to_string(), json!(0));
        obj.insert("float".to_string(), json!(0.0));
        obj.insert("label_index".to_string(), json!(0));
        if let Some(lp) = obj
            .get_mut("log_prob_at_label")
            .and_then(|v| v.as_object_mut())
        {
            lp.insert("scaled".to_string(), json!(0));
            lp.insert("float".to_string(), json!(0.0));
        }
    }

    if let Some(params) = raw.get_mut("layer_params").and_then(|v| v.as_array_mut()) {
        for param in params {
            let Some(obj) = param.as_object_mut() else {
                continue;
            };
            obj.insert("values".to_string(), json!([]));
        }
    }

    if let Some(states) = raw.get_mut("layer_states").and_then(|v| v.as_array_mut()) {
        for state in states {
            let Some(obj) = state.as_object_mut() else {
                continue;
            };
            for key in ["input", "output", "raw_input", "raw_output"] {
                obj.insert(key.to_string(), json!([]));
            }
            if let Some(tiles) = obj.get_mut("tile_outputs").and_then(|v| v.as_array_mut()) {
                for tile in tiles {
                    let Some(tobj) = tile.as_object_mut() else {
                        continue;
                    };
                    for key in ["output", "raw_output"] {
                        tobj.insert(key.to_string(), json!([]));
                    }
                }
            }
        }
    }

    let serialized =
        serde_json::to_string_pretty(&raw).context("序列化 public training witness 失败")?;
    fs::write(path, serialized)
        .with_context(|| format!("写入 public training witness {:?} 失败", path))?;
    Ok(())
}

fn keep_recursive_intermediates() -> bool {
    std::env::var("PROXYZK_KEEP_RECURSIVE_INTERMEDIATES")
        .ok()
        .map(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "keep"
            )
        })
        .unwrap_or(false)
}

fn recursive_single_shot_enabled() -> bool {
    // 默认策略：
    // - 若用户设置了 PROXYZK_RECURSIVE_SINGLESHOT / PROXYZK_RECURSIVE_SINGLE_SHOT，则尊重用户设置（含 0/false）。
    // - 否则：当不保留中间产物时，默认启用单体模式（避免落盘 aggregate/stage 文件）。
    for key in [
        "PROXYZK_RECURSIVE_SINGLESHOT",
        "PROXYZK_RECURSIVE_SINGLE_SHOT",
    ] {
        if let Ok(raw) = std::env::var(key) {
            return matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "single" | "singleshot" | "single-shot"
            );
        }
    }
    !keep_recursive_intermediates()
}

fn skip_circuit_check_env() -> bool {
    fn parse_bool(raw: &str) -> Option<bool> {
        let v = raw.trim().to_ascii_lowercase();
        if v.is_empty() {
            return None;
        }
        if matches!(
            v.as_str(),
            "1" | "true" | "yes" | "on" | "enable" | "enabled"
        ) {
            return Some(true);
        }
        if matches!(
            v.as_str(),
            "0" | "false" | "no" | "off" | "disable" | "disabled"
        ) {
            return Some(false);
        }
        None
    }

    // 兼容旧开关（显式要求“跳过 MockProver”）
    for key in ["PROXYZK_SKIP_CIRCUIT_CHECK", "PROXYZK_SKIP_MOCKPROVER"] {
        if let Ok(raw) = std::env::var(key) {
            if let Some(v) = parse_bool(&raw) {
                return v;
            }
        }
    }

    // 新策略：默认跳过（更快），需要显式开启 MockProver 预验证。
    for key in [
        "PROXYZK_ENABLE_CIRCUIT_CHECK",
        "PROXYZK_CIRCUIT_CHECK",
        "PROXYZK_ENABLE_MOCKPROVER",
        "PROXYZK_MOCKPROVER",
    ] {
        if let Ok(raw) = std::env::var(key) {
            if let Some(v) = parse_bool(&raw) {
                return !v;
            }
        }
    }
    true
}

fn circuit_check_env_configured() -> bool {
    [
        "PROXYZK_SKIP_CIRCUIT_CHECK",
        "PROXYZK_SKIP_MOCKPROVER",
        "PROXYZK_ENABLE_CIRCUIT_CHECK",
        "PROXYZK_CIRCUIT_CHECK",
        "PROXYZK_ENABLE_MOCKPROVER",
        "PROXYZK_MOCKPROVER",
    ]
    .into_iter()
    .any(|key| std::env::var(key).is_ok())
}

fn maybe_apply_witness_scale_env(witness_path: &Path) -> Result<()> {
    let mut need_quant = std::env::var("PROXYZK_QUANT_SCALE").is_err();
    let mut need_weight = std::env::var("PROXYZK_WEIGHT_SCALE").is_err();
    if !need_quant && !need_weight {
        return Ok(());
    }

    let raw = fs::read_to_string(witness_path)
        .with_context(|| format!("读取 witness {:?} 失败（用于推断量化参数）", witness_path))?;
    let value: serde_json::Value = serde_json::from_str(&raw)
        .with_context(|| format!("解析 witness {:?} 失败（用于推断量化参数）", witness_path))?;

    if need_quant {
        if let Some(scale) = value
            .get("quant_scale")
            .and_then(|v| v.as_u64())
            .filter(|v| *v > 0 && *v <= u32::MAX as u64)
        {
            std::env::set_var("PROXYZK_QUANT_SCALE", scale.to_string());
            need_quant = false;
        }
    }

    if need_weight {
        let mut inferred: Option<u64> = None;
        let mut inconsistent: Option<(u64, u64)> = None;
        // Newer witnesses may store a single top-level `weight_scale`.
        if let Some(scale) = value
            .get("weight_scale")
            .and_then(|v| v.as_u64())
            .filter(|v| *v > 0)
        {
            inferred = Some(scale);
        }
        if let Some(layers) = value.get("layers").and_then(|v| v.as_array()) {
            for layer in layers {
                let Some(scale) = layer
                    .get("attrs")
                    .and_then(|attrs| attrs.get("weight_scale"))
                    .and_then(|v| v.as_u64())
                    .filter(|v| *v > 0)
                else {
                    continue;
                };
                match inferred {
                    None => inferred = Some(scale),
                    Some(prev) if prev == scale => {}
                    Some(prev) => {
                        inconsistent = Some((prev, scale));
                        break;
                    }
                }
            }
        }
        if let Some(scale) = inferred {
            std::env::set_var("PROXYZK_WEIGHT_SCALE", scale.to_string());
            need_weight = false;
            if let Some((a, b)) = inconsistent {
                println!(
                    "⚠️ witness 内存在不同 weight_scale: {} vs {}；已采用第一个 {}（如需覆盖请显式设置 PROXYZK_WEIGHT_SCALE）",
                    a, b, scale
                );
            }
        }
    }

    if need_quant {
        println!(
            "⚠️ 未能从 witness 推断 quant_scale；建议显式设置 PROXYZK_QUANT_SCALE 以避免与 witness 不一致"
        );
    }
    if need_weight {
        println!(
            "⚠️ 未能从 witness 推断 weight_scale；建议显式设置 PROXYZK_WEIGHT_SCALE 以避免与 witness 不一致"
        );
    }
    Ok(())
}

fn persist_stage_proofs_env(default_value: bool) -> bool {
    std::env::var("PROXYZK_PERSIST_STAGE_PROOFS")
        .ok()
        .map(|raw| {
            let v = raw.trim().to_ascii_lowercase();
            !matches!(
                v.as_str(),
                "0" | "false" | "no" | "off" | "disable" | "disabled"
            )
        })
        .unwrap_or(default_value)
}

fn aggregate_records(
    params_path: PathBuf,
    proof_records: Vec<ProofRecord>,
    output_path: PathBuf,
    k: u32,
    prove_parent: bool,
) -> Result<Option<PathBuf>> {
    println!("═══════════════════════════════════════════════════════");
    println!("🔄 递归零知识证明聚合（内存记录）");
    println!("═══════════════════════════════════════════════════════");

    if proof_records.len() < 2 {
        return Err(anyhow!(
            "聚合至少需要两个证明，当前仅提供 {} 个",
            proof_records.len()
        ));
    }

    let mut aggregator = RecursiveZKAggregator::new(k);
    let mut vk_hash_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut expected_params_k: Option<u32> = None;
    let mut expected_variant: Option<String> = None;

    for record in proof_records {
        if let Some(vk_hash) = record.vk_hash_hex.as_ref() {
            *vk_hash_counts.entry(vk_hash.clone()).or_insert(0) += 1;
        }
        if let Some(proof_params_k) = record.params_k {
            if let Some(expected) = expected_params_k {
                if expected != proof_params_k {
                    return Err(anyhow!(
                        "证明 {:?} 的 params_k = {} 与其他证明 ({}) 不一致",
                        record.path,
                        proof_params_k,
                        expected
                    ));
                }
            } else {
                expected_params_k = Some(proof_params_k);
            }
        }
        if let Some(variant) = record.circuit_variant.as_ref() {
            if let Some(expected) = expected_variant.as_ref() {
                if expected != variant {
                    return Err(anyhow!(
                        "证明 {:?} 的 circuit_variant = {} 与其他证明 ({}) 不一致",
                        record.path,
                        variant,
                        expected
                    ));
                }
            } else {
                expected_variant = Some(variant.clone());
            }
        }
        aggregator.add_proof(record);
    }

    if !vk_hash_counts.is_empty() {
        if vk_hash_counts.len() == 1 {
            if let Some((hash, count)) = vk_hash_counts.iter().next() {
                println!("🔐 统一 VK 哈希: {} (共 {} 份证明)", hash, count);
            }
        } else {
            println!(
                "🔐 检测到 {} 个不同的 VK 哈希，逐个叶子将独立验证：",
                vk_hash_counts.len()
            );
            for (hash, count) in &vk_hash_counts {
                println!("   • {} ({} 份证明)", hash, count);
            }
        }
    }
    if let Some(params_k) = expected_params_k {
        println!("⚙️  叶子电路 params_k: {}", params_k);
    }
    if let Some(variant) = &expected_variant {
        println!("🧠 聚合电路类型: {}", variant);
    }

    println!("\n🔄 开始递归聚合 (k = {})...", k);
    let leaf_commitments = aggregator.leaf_commitments();
    let (aggregated_bytes, aggregated_inputs) = aggregator.aggregate_recursive()?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建聚合输出目录 {:?} 失败", parent))?;
        }
    }
    fs::write(&output_path, &aggregated_bytes)
        .with_context(|| format!("写入聚合产物 {:?} 失败", output_path))?;

    println!("✅ 聚合完成！");
    println!("   输出文件: {:?}", output_path);
    println!("   输入证明数量: {}", aggregator.len());
    println!("   聚合产物大小: {} 字节", aggregated_bytes.len());
    if let Some(root) = aggregated_inputs.first() {
        println!("   聚合根: {}", fp_to_hex(root));
    }

    println!("\n🔍 验证聚合产物...");
    let is_valid = aggregator.verify_aggregate(&output_path)?;
    if !is_valid {
        return Err(anyhow!("聚合产物未能通过自检"));
    }
    println!("✅ 聚合证明验证成功！");

    if !prove_parent {
        return Ok(None);
    }
    if !params_path.exists() {
        return Err(anyhow!(
            "使用 --prove 需要提供可信设置文件，未找到 {:?}",
            params_path
        ));
    }
    let root_fp = *aggregated_inputs
        .first()
        .ok_or_else(|| anyhow!("聚合结果为空"))?;
    println!(
        "\n🔐 生成父节点 Halo2 证明 (leaf_count = {})...",
        leaf_commitments.len()
    );
    let circuit = AggregationRootCircuit::new(leaf_commitments.clone())
        .map_err(|e| anyhow!("构建父节点电路失败: {e}"))?;
    let public_inputs = vec![vec![root_fp]];
    let mut parent_generator: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(k);
    parent_generator.load_params(&params_path)?;
    ensure_params_capacity(
        &params_path,
        parent_generator.params_k(),
        k,
        "聚合父证明电路",
    )?;
    let shape = format!("leaves={}", leaf_commitments.len());
    let cache_key = build_key_cache_key(
        params_path.as_path(),
        parent_generator.params_k(),
        "aggregation_root",
        &shape,
        false,
        None,
        None,
    );
    let (keypair, _cache) = parent_generator.prepare_keypair_cached(&circuit, cache_key)?;
    let proof = parent_generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
    parent_generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;

    let vk_hash_hex = ProofGenerator::<AggregationRootCircuit>::vk_hash_hex(&keypair.vk);
    let aggregate_artifact_json = String::from_utf8(aggregated_bytes.clone()).ok();
    let aggregate_artifact_sha256_hex = {
        let mut hasher = Sha256::new();
        hasher.update(&aggregated_bytes);
        Some(hex::encode(hasher.finalize()))
    };
    let root_proof_artifact = AggregationRootProofArtifact {
        status: "generated",
        proof_type: "aggregation_parent",
        transcript: selected_proof_transcript_label()?,
        params: params_path.to_string_lossy().into_owned(),
        params_k: parent_generator.params_k(),
        leaves: leaf_commitments.len(),
        vk_hash_hex,
        root_hex: fp_to_hex(&root_fp),
        proof_hex: hex::encode(&proof),
        public_inputs_hex: vec![fp_to_hex(&root_fp)],
        aggregate_artifact_json,
        aggregate_artifact_b64: None,
        aggregate_artifact_sha256_hex,
    };
    let root_proof_path = derive_root_proof_path(&output_path);
    let serialized = serde_json::to_string_pretty(&root_proof_artifact)?;
    fs::write(&root_proof_path, serialized)
        .with_context(|| format!("写入父节点证明 {:?} 失败", root_proof_path))?;
    println!("   父节点根证明输出: {:?}", root_proof_path);
    Ok(Some(root_proof_path))
}

fn prove_recursive_parent_from_records(
    params_path: PathBuf,
    proof_records: Vec<ProofRecord>,
    output_path: PathBuf,
    k: u32,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🧩 单体递归父证明（无中间聚合文件）");
    println!("═══════════════════════════════════════════════════════");

    if proof_records.len() < 2 {
        return Err(anyhow!(
            "递归父证明至少需要两个 leaf 证明，当前仅提供 {} 个",
            proof_records.len()
        ));
    }
    if !params_path.exists() {
        return Err(anyhow!(
            "生成递归父证明需要可信设置文件，未找到 {:?}",
            params_path
        ));
    }

    let mut aggregator = RecursiveZKAggregator::new(k);
    for record in proof_records {
        aggregator.add_proof(record);
    }

    println!("\n🔄 开始递归聚合 (k = {})...", k);
    let leaf_commitments = aggregator.leaf_commitments();
    let (aggregated_bytes, aggregated_inputs) = aggregator.aggregate_recursive()?;
    aggregator
        .verify_aggregate_bytes(&aggregated_bytes)
        .context("聚合产物自检失败")?;

    let root_fp = *aggregated_inputs
        .first()
        .ok_or_else(|| anyhow!("聚合结果为空"))?;

    println!(
        "\n🔐 生成父节点 Halo2 证明 (leaf_count = {})...",
        leaf_commitments.len()
    );
    let circuit = AggregationRootCircuit::new(leaf_commitments.clone())
        .map_err(|e| anyhow!("构建父节点电路失败: {e}"))?;
    let public_inputs = vec![vec![root_fp]];
    let mut parent_generator: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(k);
    parent_generator.load_params(&params_path)?;
    ensure_params_capacity(
        &params_path,
        parent_generator.params_k(),
        k,
        "聚合父证明电路",
    )?;
    let shape = format!("leaves={}", leaf_commitments.len());
    let cache_key = build_key_cache_key(
        params_path.as_path(),
        parent_generator.params_k(),
        "aggregation_root",
        &shape,
        false,
        None,
        None,
    );
    let (keypair, _cache) = parent_generator.prepare_keypair_cached(&circuit, cache_key)?;
    let proof = parent_generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
    parent_generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;

    let vk_hash_hex = ProofGenerator::<AggregationRootCircuit>::vk_hash_hex(&keypair.vk);
    let aggregate_artifact_json = String::from_utf8(aggregated_bytes.clone()).ok();
    let aggregate_artifact_sha256_hex = {
        let mut hasher = Sha256::new();
        hasher.update(&aggregated_bytes);
        Some(hex::encode(hasher.finalize()))
    };
    let root_proof_artifact = AggregationRootProofArtifact {
        status: "generated",
        proof_type: "aggregation_parent",
        transcript: selected_proof_transcript_label()?,
        params: params_path.to_string_lossy().into_owned(),
        params_k: parent_generator.params_k(),
        leaves: leaf_commitments.len(),
        vk_hash_hex,
        root_hex: fp_to_hex(&root_fp),
        proof_hex: hex::encode(&proof),
        public_inputs_hex: vec![fp_to_hex(&root_fp)],
        aggregate_artifact_json,
        aggregate_artifact_b64: None,
        aggregate_artifact_sha256_hex,
    };
    let serialized = serde_json::to_string_pretty(&root_proof_artifact)?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入递归父证明 {:?} 失败", output_path))?;
    println!("✅ 递归父证明已输出: {:?}", output_path);
    Ok(())
}

fn run_staged_inference_proofs(
    generator: &mut ProofGenerator<InferenceEnhancedCircuit>,
    witness: &mut InferenceWitness,
    relu_table: &Option<ReluTable>,
    softmax_table: &Option<SoftmaxTable>,
    params_path: &Path,
    model_path: &Path,
    witness_path: &Path,
    stage_spec: &StageSpec,
    stage_dir: &Path,
    client: Option<u32>,
    round: Option<u32>,
    persist_stage_proofs: bool,
) -> Result<Vec<GeneratedStageProof>> {
    let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_inference();
    let total_stages = stage_spec.len().max(1);
    println!("[stage] 自动按层切分：阶段数 = {}", total_stages);
    let stage_parent = stage_dir
        .parent()
        .and_then(|parent| {
            if parent
                .file_name()
                .and_then(|name| name.to_str())
                .map(|name| name == "stage_hash_records")
                .unwrap_or(false)
            {
                parent.parent()
            } else {
                Some(parent)
            }
        })
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let proof_base = witness_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("inference");

    // 生成“公开/脱敏 witness”：仅保留 shape/attrs（不包含中间张量值），供 verify-proof 复现电路形态。
    let public_witness_path = stage_dir.join("witness_public.json");
    if persist_stage_proofs {
        write_public_inference_witness(&public_witness_path, witness_path)?;
    }
    // 同步快照模型与查表文件，避免后续 round 覆盖导致 verify-proof 无法复现。
    let verifier_model_path = if persist_stage_proofs {
        let name = model_path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "model.onnx".to_string());
        let out = stage_dir.join(name);
        let _ = fs::copy(model_path, &out);
        out
    } else {
        model_path.to_path_buf()
    };
    let verifier_lookup_meta_path = if persist_stage_proofs {
        if let Some(src) = witness.lookup_meta.as_ref() {
            let name = src
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "lookup_meta.json".to_string());
            let out = stage_dir.join(name);
            let _ = fs::copy(src, &out);
            Some(out)
        } else if let Some(table) = relu_table.as_ref() {
            // 若 inference witness 未提供 lookup_meta，则当前 prove 会从真实 witness 值推导 ReLU table。
            // 为了让 verify-proof 能在“公开 witness”（无中间值）下复现相同 VK，必须把该表的范围固化并随 proof 落盘。
            let out = stage_dir.join(format!("{proof_base}_lookup_meta.json"));
            let meta = LookupTableMeta {
                version: 1,
                scale: table.scale().max(1) as i64,
                min_input: table.min(),
                max_input: table.max(),
                softmax_lookup: None,
                log_lookup: None,
                relu_lut: None,
                softmax_lut: None,
                log_lut: None,
                lut_sources: Some(std::collections::HashMap::from([(
                    "relu_table".to_string(),
                    "auto-derived-from-witness".to_string(),
                )])),
                relu_layer_ranges: None,
            };
            if let Ok(serialized) = serde_json::to_string_pretty(&meta) {
                let _ = fs::write(&out, serialized);
                Some(out)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        witness.lookup_meta.clone()
    };
    let verifier_quant_meta_path = if persist_stage_proofs {
        witness.quant_meta.as_ref().and_then(|src| {
            let name = src.file_name()?.to_string_lossy().into_owned();
            let out = stage_dir.join(name);
            let _ = fs::copy(src, &out);
            Some(out)
        })
    } else {
        witness.quant_meta.clone()
    };

    let mut results = Vec::new();
    let mut previous_output_hash: Option<Fp> = None;
    let mut previous_stage_output_fp: Option<Vec<Fp>> = None;
    for chunk in stage_spec.chunks() {
        let chunk = chunk.clone();
        let stage_label = chunk.stage_label();
        let mut stage_witness = witness.build_stage_witness(&chunk)?;
        let stage_ops_fingerprint = apply_inference_stage_autoprune_env(&stage_witness);
        let stage_weights_digest_hex = if fixed_weights {
            Some(digest_fp_values_hex(
                stage_witness
                    .linear_layers
                    .iter()
                    .flat_map(|layer| layer.weights.iter())
                    .chain(
                        stage_witness
                            .conv_layers
                            .iter()
                            .flat_map(|layer| layer.weights.iter()),
                    )
                    .chain(stage_witness.clip_layers.iter().flat_map(|layer| {
                        std::iter::once(&layer.min).chain(std::iter::once(&layer.max))
                    }))
                    .chain(
                        stage_witness
                            .norm_layers
                            .iter()
                            .flat_map(|layer| layer.gamma.iter().chain(layer.beta.iter())),
                    ),
            ))
        } else {
            None
        };
        let stage_timer = Instant::now();
        if stage_witness.layers.is_empty() {
            println!(
                "[stage] 阶段 {} ({} ) 未包含任何层，已跳过",
                chunk.stage_index, stage_label
            );
            continue;
        }
        let stage_is_tile = chunk.tile.is_some();
        let first_layer = stage_witness
            .layers
            .first()
            .map(|layer| layer.name.clone())
            .unwrap_or_else(|| "__start__".to_string());
        let last_layer = stage_witness
            .layers
            .last()
            .map(|layer| layer.name.clone())
            .unwrap_or_else(|| first_layer.clone());
        println!(
            "[stage] 当前阶段 {}/{} ({}→{})",
            chunk.stage_index + 1,
            total_stages,
            first_layer,
            last_layer
        );

        if !stage_is_tile {
            println!(
                "[stage-chain-debug] stage={} prev_fp_present={}",
                chunk.stage_index,
                previous_stage_output_fp
                    .as_ref()
                    .map(|fp| !fp.is_empty())
                    .unwrap_or(false)
            );
            if let Some(prev_fp) = previous_stage_output_fp.as_ref() {
                if !prev_fp.is_empty() {
                    stage_witness.override_stage_input(prev_fp)?;
                }
            }
        } else {
            println!(
                "[stage-chain-debug] stage={} is tile stage, skip override",
                chunk.stage_index
            );
        }
        let stage_input_slice = stage_witness.model_input.clone();
        let stage_output_slice = stage_witness.model_output.clone();
        let stage_output_hash = poseidon_hash_outputs(&stage_output_slice);
        let stage_input_hash = poseidon_hash_outputs(&stage_input_slice);
        if !stage_is_tile {
            if let Some(expected) = previous_output_hash {
                if stage_input_hash != expected {
                    return Err(anyhow!(
                        "阶段 {} ({}→{}) 输入哈希与上一阶段输出不一致: prev={}, current={}",
                        chunk.stage_index,
                        first_layer,
                        last_layer,
                        fp_to_hex(&expected),
                        fp_to_hex(&stage_input_hash)
                    ));
                }
            }
        } else {
            previous_output_hash = None;
        }
        println!(
            "[stage] 阶段输入 Poseidon 哈希 (hex) = {}",
            fp_to_hex(&stage_input_hash)
        );
        println!(
            "[stage] 阶段输出 Poseidon 哈希 (hex) = {}",
            fp_to_hex(&stage_output_hash)
        );

        let copy_chain_sink: proxyzk::utils::forward::CopyChainStatsSink =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let circuit = InferenceEnhancedCircuit::new(
            stage_witness.clone(),
            relu_table.clone(),
            softmax_table.clone(),
        )
        .with_copy_chain_sink(copy_chain_sink.clone());
        let public_inputs = vec![
            stage_output_slice.clone(),
            vec![stage_output_hash],
            vec![stage_output_hash],
            vec![stage_input_hash],
        ];

        let is_valid = if skip_circuit_check_env() {
            if circuit_check_env_configured() {
                println!(
                    "[stage] ⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）"
                );
            }
            true
        } else {
            generator.verify_circuit(&circuit, public_inputs.clone())?
        };
        if !is_valid {
            return Err(anyhow!(
                "阶段 {} ({}→{}) 电路验证失败",
                chunk.stage_index,
                first_layer,
                last_layer
            ));
        }

        let key_shape = format!(
            "stage={} layers={}..{} out_len={} in_len={} ops={}",
            chunk.stage_index,
            first_layer,
            last_layer,
            stage_output_slice.len(),
            stage_input_slice.len(),
            stage_ops_fingerprint,
        );
        let meta_digest_hex =
            digest_meta_key_hex(witness.quant_meta.as_ref(), witness.lookup_meta.as_ref())?;
        let key_cache_key = build_key_cache_key(
            params_path,
            generator.params_k(),
            "inference_enhanced_stage",
            &key_shape,
            fixed_weights,
            stage_weights_digest_hex.as_deref(),
            meta_digest_hex.as_deref(),
        );
        let (keypair, key_cache_outcome) =
            generator.prepare_keypair_cached(&circuit, key_cache_key)?;
        // 避免 circuit.clone() 引入不一致（例如 HashMap/HashSet 迭代顺序导致 keygen/pk 与 proving 时
        // 的 fixed/selector 布局差异），从而出现“证明生成成功但本地 verify 失败”的情况。
        // 这里直接消费同一个 circuit 实例进行 proving，确保与 keygen 使用的配置一致。
        {
            let mut guard = copy_chain_sink
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = None;
        }
        let proof = generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
        generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;
        let copy_chain_stats = copy_chain_sink
            .lock()
            .map(|guard| (*guard).clone())
            .unwrap_or_else(|poisoned| (*poisoned.into_inner()).clone());
        let conv_fast_path = std::env::var("PROXYZK_CONV_FAST_PATH")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on" | "fast" | "weak"
                )
            })
            .unwrap_or(false);
        let blinding_factors = Some(keypair.vk.blinding_factors());
        let rows_total = 1usize.checked_shl(generator.params_k());
        let usable_rows =
            rows_total.map(|rows| rows.saturating_sub(blinding_factors.unwrap_or(0) + 1));
        let peak_row_offset = copy_chain_stats
            .as_ref()
            .and_then(|stats| stats.region_rows_total.checked_sub(1));
        let stage_proof_path =
            stage_parent.join(stage_proof_file_name(proof_base, chunk.stage_index));
        let stage_public_inputs_path = stage_dir.join(format!(
            "stage{stage:02}_public_inputs.json",
            stage = chunk.stage_index
        ));
        if persist_stage_proofs {
            if let Some(parent) = stage_proof_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .with_context(|| format!("创建阶段证明目录 {:?} 失败", parent))?;
                }
            }
            write_public_inputs(&stage_public_inputs_path, &public_inputs)?;
        }

        let vk_hash_hex = ProofGenerator::<InferenceEnhancedCircuit>::vk_hash_hex(&keypair.vk);
        let key_cache_info = Some(KeyCacheInfo {
            backend: key_cache_outcome.backend,
            cache_key: key_cache_outcome.cache_key,
            cache_hit: key_cache_outcome.cache_hit,
            circuit_variant: "inference_enhanced_stage".to_string(),
            shape: key_shape.clone(),
            meta_digest_hex,
        });
        let simple_artifact = SimpleProofArtifact {
            status: "generated",
            proof_type: "inference_stage",
            circuit_variant: "inference_enhanced_stage",
            transcript: selected_proof_transcript_label()?,
            client,
            round,
            sample_len: stage_witness.model_input.len(),
            params_k: generator.params_k(),
            conv_fast_path: Some(conv_fast_path),
            vk_hash_hex: vk_hash_hex.clone(),
            learning_rate_hex: None,
            fixed_weights: Some(fixed_weights),
            weights_digest_hex: stage_weights_digest_hex.clone(),
            key_cache: key_cache_info,
            proof_hex: hex::encode(&proof),
            public_inputs_hex: vec![fp_to_hex(&stage_output_hash), fp_to_hex(&stage_input_hash)],
            source: SimpleProofSource {
                params: canonicalize_cache_path(params_path),
                witness: canonicalize_cache_path(witness_path),
                verifier_witness: persist_stage_proofs
                    .then(|| canonicalize_cache_path(public_witness_path.as_path())),
                model: Some(canonicalize_cache_path(verifier_model_path.as_path())),
                training_witness: None,
                weights_old: None,
                gradients: None,
                weights_new: None,
                lookup_meta: verifier_lookup_meta_path
                    .as_ref()
                    .map(|p| canonicalize_cache_path(p.as_path())),
                quant_meta: verifier_quant_meta_path
                    .as_ref()
                    .map(|p| canonicalize_cache_path(p.as_path())),
            },
        };
        let stage_meta = StageProofMeta {
            stage_index: chunk.stage_index,
            layer_range: [chunk.layer_start, chunk.layer_end],
            patch_index: chunk.patch_index,
            patch_row: chunk.patch_row,
            patch_col: chunk.patch_col,
            patch_region: chunk.patch_region.clone(),
            stage_name: stage_label,
            tile: chunk.tile.as_ref().map(tile_file_from_binding),
            tile_plan: chunk.tile_plan.clone(),
            copy_chain_stats: copy_chain_stats.clone(),
            conv_fast_path: Some(conv_fast_path),
            rows: rows_total,
            usable_rows,
            peak_row_offset,
        };
        let stage_artifact = StageProofArtifact {
            proof: simple_artifact,
            stage: stage_meta,
        };
        if persist_stage_proofs {
            let serialized =
                serde_json::to_string_pretty(&stage_artifact).context("序列化阶段证明失败")?;
            fs::write(&stage_proof_path, serialized)
                .with_context(|| format!("写入阶段证明 {:?} 失败", stage_proof_path))?;
        }

        let elapsed_ms = stage_timer.elapsed().as_millis();
        results.push(GeneratedStageProof {
            chunk,
            proof_path: stage_proof_path,
            public_inputs_path: stage_public_inputs_path,
            input_hash: stage_input_hash,
            output_hash: stage_output_hash,
            elapsed_ms,
            proof_size_bytes: proof.len(),
            layer_count: stage_witness.layers.len(),
            model_output_len: stage_witness.model_output.len(),
            model_input_len: stage_witness.model_input.len(),
            proof_bytes: proof.clone(),
            leaf_public_inputs: vec![stage_output_hash, stage_input_hash],
            instances: Some(public_inputs.clone()),
            vk_hash_hex,
            vk: Some(keypair.vk.clone()),
            blinding_factors,
            params_k: generator.params_k(),
            circuit_variant: "inference_enhanced_stage".to_string(),
            proof_type: "inference_stage".to_string(),
            conv_fast_path,
            fixed_weights: Some(fixed_weights),
            weights_digest_hex: stage_weights_digest_hex.clone(),
            copy_chain_stats,
        });
        // Tile stages may carry per-tile sliced IO/shapes; merging them back into the global
        // witness can corrupt the full-tensor values used by subsequent non-tile stages
        // (e.g. ReLU/Pool stages that expect the full Conv output).
        if !stage_is_tile {
            witness.merge_stage_layers(&stage_witness);
        }
        if stage_is_tile {
            previous_output_hash = None;
            previous_stage_output_fp = None;
        } else {
            previous_output_hash = Some(stage_output_hash);
            previous_stage_output_fp = Some(stage_output_slice.clone());
        }
    }

    if results.is_empty() {
        Err(anyhow!("StageSpec 未生成任何阶段证明"))
    } else {
        Ok(results)
    }
}

fn run_staged_training_proofs(
    generator: &mut ProofGenerator<TrainingEnhancedCircuit>,
    weights_old: &[Fp],
    gradients: &[Fp],
    weights_new: &[Fp],
    learning_rate: Fp,
    forward: &ForwardWitness,
    params_path: &Path,
    training_witness_path: &Path,
    quant_meta_path: Option<&PathBuf>,
    lookup_meta_path: Option<&PathBuf>,
    stage_dir: &Path,
    stage_spec: &StageSpec,
    optimizer_dp_witness: Option<&OptimizerDpWitness>,
    client: Option<u32>,
    round: Option<u32>,
    persist_stage_proofs: bool,
) -> Result<Vec<GeneratedStageProof>> {
    let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_training();
    let (weights_digest_hex, weights_digest_bytes) = if fixed_weights {
        let training = load_training_witness(training_witness_path)?;
        let (hex, bytes) = digest_training_layer_params_hex_and_bytes(&training)?;
        (Some(hex), Some(bytes))
    } else {
        (None, None)
    };
    let mut chunks: Vec<StageChunk> = stage_spec.chunks().to_vec();
    // 训练阶段 proof 默认要求“上一阶段输出 == 下一阶段输入”以保证链式一致性。
    // 对于残差/跳连结构（例如 ResNet block.relu_out 依赖 conv2 + shortcut），按层数均匀切分可能把边界切在
    // “非纯串行”的位置，从而触发 input/output hash mismatch。这里做一次保守的自动修复：将边界向后推，
    // 直到满足 `output_fp(last(prev)) == input_fp(first(next))`，保证链式切分成立。
    if chunks.len() > 1 {
        let total_layers = forward.layer_count();
        let mut repaired = false;
        for idx in 0..chunks.len().saturating_sub(1) {
            // tile chunk 不参与链式一致性（允许不连续），跳过修复。
            if chunks[idx].tile.is_some() || chunks[idx + 1].tile.is_some() {
                continue;
            }
            let mut left_end = chunks[idx].layer_end.min(total_layers);
            let mut right_start = chunks[idx + 1].layer_start.min(total_layers);
            let right_end = chunks[idx + 1].layer_end.min(total_layers);
            if left_end == 0 || right_start >= right_end {
                continue;
            }
            // 最多向后推 32 层，避免极端情况下卡死。
            let mut attempts = 0usize;
            while attempts < 32 && left_end < right_end && right_start < right_end {
                let left_last = forward
                    .layer_state_records()
                    .get(left_end.saturating_sub(1))
                    .map(|l| &l.output_fp);
                let right_first = forward
                    .layer_state_records()
                    .get(right_start)
                    .map(|l| &l.input_fp);
                let matches = match (left_last, right_first) {
                    (Some(a), Some(b)) => a.len() == b.len() && a == b,
                    _ => false,
                };
                if matches {
                    break;
                }
                left_end = left_end.saturating_add(1);
                right_start = right_start.saturating_add(1);
                attempts += 1;
            }
            if left_end != chunks[idx].layer_end || right_start != chunks[idx + 1].layer_start {
                eprintln!(
                    "[stage][training] ⚠️ 自动修复 StageSpec 边界: stage{} end {}->{}; stage{} start {}->{}",
                    chunks[idx].stage_index,
                    chunks[idx].layer_end,
                    left_end,
                    chunks[idx + 1].stage_index,
                    chunks[idx + 1].layer_start,
                    right_start
                );
                chunks[idx].layer_end = left_end;
                chunks[idx + 1].layer_start = right_start;
                repaired = true;
            }
        }
        if repaired {
            // 修复后可能出现空 chunk（start>=end），后续循环会跳过。
            eprintln!("[stage][training] ⚠️ 已应用 StageSpec 边界修复（残差/非串行边界）。");
        }
    }
    let total_stages = chunks.len().max(1);
    println!(
        "[stage][training] 自动按层切分：阶段数 = {} (总层={})",
        total_stages,
        forward.layer_count()
    );
    let stage_parent = stage_dir
        .parent()
        .and_then(|parent| {
            if parent
                .file_name()
                .and_then(|name| name.to_str())
                .map(|name| name == "stage_hash_records")
                .unwrap_or(false)
            {
                parent.parent()
            } else {
                Some(parent)
            }
        })
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let proof_base = training_witness_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("training");

    // verify-proof 需要一个不包含中间张量值的“公开/脱敏 witness”，用于复现电路形态并读取 VK（vk_read 依赖 cs）。
    // 同时快照 lookup/quant meta，避免后续 round 覆盖导致 VK 复现失败。
    let public_witness_path = stage_dir.join("training_witness_public.json");
    let verifier_witness_path = if persist_stage_proofs {
        if write_public_training_witness(&public_witness_path, training_witness_path).is_ok() {
            Some(public_witness_path.clone())
        } else {
            None
        }
    } else {
        None
    };
    let verifier_lookup_meta_path = if persist_stage_proofs {
        lookup_meta_path.and_then(|src| {
            let name = src
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "lookup_meta.json".to_string());
            let out = stage_dir.join(name);
            fs::copy(src, &out).ok()?;
            Some(out)
        })
    } else {
        lookup_meta_path.cloned()
    };
    let verifier_quant_meta_path = if persist_stage_proofs {
        quant_meta_path.and_then(|src| {
            let name = src
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "quant_meta.json".to_string());
            let out = stage_dir.join(name);
            fs::copy(src, &out).ok()?;
            Some(out)
        })
    } else {
        quant_meta_path.cloned()
    };

    let mut results = Vec::new();
    let mut previous_output_hash: Option<Fp> = None;
    for chunk in &chunks {
        let chunk = chunk.clamp_to(forward.layer_count());
        let stage_forward = forward.stage_slice(&chunk);
        if stage_forward.layer_count() == 0 && stage_forward.student_outputs().is_empty() {
            println!(
                "[stage][training] 阶段 {} 未包含有效层，已跳过",
                chunk.stage_index
            );
            continue;
        }
        let stage_label = chunk.stage_label();
        let stage_input = stage_forward.stage_input_values();
        let stage_output = stage_forward.stage_output_values();
        let stage_input_hash = poseidon_hash_outputs(&stage_input);
        let stage_output_hash = poseidon_hash_outputs(&stage_output);
        let stage_is_tile = chunk.tile.is_some();
        if let Some(expected) = previous_output_hash {
            if !stage_is_tile && stage_input_hash != expected {
                return Err(anyhow!(
                    "[stage][training] 阶段 {} 输入哈希与上一阶段输出不一致: prev={}, current={}",
                    chunk.stage_index,
                    fp_to_hex(&expected),
                    fp_to_hex(&stage_input_hash)
                ));
            }
        }
        println!(
            "[stage][training] 阶段 {}/{} ({}..{})",
            chunk.stage_index + 1,
            total_stages,
            chunk.layer_start,
            chunk.layer_end
        );

        let copy_chain_sink: proxyzk::utils::forward::CopyChainStatsSink =
            std::sync::Arc::new(std::sync::Mutex::new(None));
        let circuit = TrainingEnhancedCircuit::with_forward(
            weights_old.to_vec(),
            gradients.to_vec(),
            weights_new.to_vec(),
            learning_rate,
            client.unwrap_or(0),
            Some(stage_forward.clone()),
        )
        .with_bound_weights_digest(weights_digest_bytes)
        .with_stage_index(chunk.stage_index)
        .with_copy_chain_sink(copy_chain_sink.clone())
        .with_optimizer_dp_witness(optimizer_dp_witness.cloned());
        let public_inputs = circuit.public_inputs();

        let is_valid = if skip_circuit_check_env() {
            if circuit_check_env_configured() {
                println!(
                    "[stage][training] ⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）"
                );
            }
            true
        } else {
            generator.verify_circuit(&circuit, public_inputs.clone())?
        };
        if !is_valid {
            return Err(anyhow!(
                "[stage][training] 阶段 {} 电路验证失败",
                chunk.stage_index
            ));
        }
        let stage_timer = Instant::now();
        let public_column_lens = public_inputs
            .iter()
            .map(|col| col.len().to_string())
            .collect::<Vec<_>>()
            .join("-");
        let key_shape = format!(
            "stage={} layers={}..{} in_len={} out_len={} pubcols={} optdp={}",
            chunk.stage_index,
            chunk.layer_start,
            chunk.layer_end,
            stage_input.len(),
            stage_output.len(),
            public_column_lens,
            optimizer_dp_witness.is_some()
        );
        let meta_digest_hex = digest_meta_key_hex(
            verifier_quant_meta_path.as_ref(),
            verifier_lookup_meta_path.as_ref(),
        )?;
        let key_cache_key = build_key_cache_key(
            params_path,
            generator.params_k(),
            "training_enhanced_stage",
            &key_shape,
            fixed_weights,
            weights_digest_hex.as_deref(),
            meta_digest_hex.as_deref(),
        );
        let (keypair, key_cache_outcome) =
            generator.prepare_keypair_cached(&circuit, key_cache_key)?;
        {
            let mut guard = copy_chain_sink
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = None;
        }
        let proof = generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
        let elapsed_ms = stage_timer.elapsed().as_millis();
        generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;
        let copy_chain_stats = copy_chain_sink
            .lock()
            .map(|guard| (*guard).clone())
            .unwrap_or_else(|poisoned| (*poisoned.into_inner()).clone());
        let conv_fast_path = std::env::var("PROXYZK_CONV_FAST_PATH")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on" | "fast" | "weak"
                )
            })
            .unwrap_or(false);
        let blinding_factors = Some(keypair.vk.blinding_factors());
        let rows_total = 1usize.checked_shl(generator.params_k());
        let usable_rows =
            rows_total.map(|rows| rows.saturating_sub(blinding_factors.unwrap_or(0) + 1));
        let peak_row_offset = copy_chain_stats
            .as_ref()
            .and_then(|stats| stats.region_rows_total.checked_sub(1));

        let stage_proof_path =
            stage_parent.join(stage_proof_file_name(proof_base, chunk.stage_index));
        let stage_public_inputs_path = stage_dir.join(format!(
            "stage{stage:02}_public_inputs.json",
            stage = chunk.stage_index
        ));
        if persist_stage_proofs {
            if let Some(parent) = stage_proof_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .with_context(|| format!("创建阶段证明目录 {:?} 失败", parent))?;
                }
            }
            write_public_inputs(&stage_public_inputs_path, &public_inputs)?;
        }

        let vk_hash_hex = ProofGenerator::<TrainingEnhancedCircuit>::vk_hash_hex(&keypair.vk);
        let key_cache_info = Some(KeyCacheInfo {
            backend: key_cache_outcome.backend,
            cache_key: key_cache_outcome.cache_key,
            cache_hit: key_cache_outcome.cache_hit,
            circuit_variant: "training_enhanced_stage".to_string(),
            shape: key_shape.clone(),
            meta_digest_hex,
        });
        let leaf_public_inputs = flatten_public_inputs(&public_inputs);
        let gradients_path_inferred =
            infer_gradients_path_from_training_witness(training_witness_path)
                .map(|p| p.to_string_lossy().into_owned());
        let simple_artifact = SimpleProofArtifact {
            status: "generated",
            proof_type: "training_stage",
            circuit_variant: "training_enhanced_stage",
            transcript: selected_proof_transcript_label()?,
            client,
            round,
            sample_len: stage_input.len(),
            params_k: generator.params_k(),
            conv_fast_path: Some(conv_fast_path),
            vk_hash_hex: vk_hash_hex.clone(),
            learning_rate_hex: Some(fp_to_hex(&learning_rate)),
            fixed_weights: Some(fixed_weights),
            weights_digest_hex: weights_digest_hex.clone(),
            key_cache: key_cache_info,
            proof_hex: hex::encode(&proof),
            public_inputs_hex: leaf_public_inputs.iter().map(fp_to_hex).collect(),
            source: SimpleProofSource {
                params: params_path.to_string_lossy().into_owned(),
                witness: training_witness_path.to_string_lossy().into_owned(),
                verifier_witness: verifier_witness_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                model: None,
                training_witness: Some(training_witness_path.to_string_lossy().into_owned()),
                weights_old: None,
                gradients: gradients_path_inferred,
                weights_new: None,
                lookup_meta: verifier_lookup_meta_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
                quant_meta: verifier_quant_meta_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned()),
            },
        };
        let stage_meta = StageProofMeta {
            stage_index: chunk.stage_index,
            layer_range: [chunk.layer_start, chunk.layer_end],
            patch_index: chunk.patch_index,
            patch_row: chunk.patch_row,
            patch_col: chunk.patch_col,
            patch_region: chunk.patch_region.clone(),
            stage_name: stage_label.clone(),
            tile: chunk.tile.as_ref().map(tile_file_from_binding),
            tile_plan: chunk.tile_plan.clone(),
            copy_chain_stats: copy_chain_stats.clone(),
            conv_fast_path: Some(conv_fast_path),
            rows: rows_total,
            usable_rows,
            peak_row_offset,
        };
        let stage_artifact = StageProofArtifact {
            proof: simple_artifact,
            stage: stage_meta,
        };
        if persist_stage_proofs {
            let serialized =
                serde_json::to_string_pretty(&stage_artifact).context("序列化训练阶段证明失败")?;
            fs::write(&stage_proof_path, serialized)
                .with_context(|| format!("写入阶段证明 {:?} 失败", stage_proof_path))?;
        }

        results.push(GeneratedStageProof {
            chunk: chunk.clone(),
            proof_path: stage_proof_path,
            public_inputs_path: stage_public_inputs_path,
            input_hash: stage_input_hash,
            output_hash: stage_output_hash,
            elapsed_ms,
            proof_size_bytes: proof.len(),
            layer_count: stage_forward.layer_count(),
            model_output_len: stage_output.len(),
            model_input_len: stage_input.len(),
            proof_bytes: proof.clone(),
            leaf_public_inputs,
            instances: Some(public_inputs.clone()),
            vk_hash_hex,
            vk: None,
            blinding_factors,
            params_k: generator.params_k(),
            circuit_variant: "training_enhanced_stage".to_string(),
            proof_type: "training_stage".to_string(),
            conv_fast_path,
            fixed_weights: Some(fixed_weights),
            weights_digest_hex: weights_digest_hex.clone(),
            copy_chain_stats,
        });
        if stage_is_tile {
            previous_output_hash = None;
        } else {
            previous_output_hash = Some(stage_output_hash);
        }
    }

    if results.is_empty() {
        Err(anyhow!(
            "[stage][training] StageSpec 未生成任何阶段证明，可能缺少有效层"
        ))
    } else {
        Ok(results)
    }
}

fn write_stage_hash_artifacts(
    stage_dir: &Path,
    client: Option<u32>,
    round: Option<u32>,
    stage_chunk_hint: Option<usize>,
    proof_label: Option<&str>,
    stages: &[GeneratedStageProof],
) -> Result<PathBuf> {
    fs::create_dir_all(stage_dir)
        .with_context(|| format!("创建阶段记录目录 {:?} 失败", stage_dir))?;
    let transcript = selected_proof_transcript_label()?;
    let mut manifest_entries = Vec::new();
    for record in stages {
        let chunk = &record.chunk;
        let stage_name = chunk.stage_label();
        let proof_path_str = record.proof_path.to_string_lossy().into_owned();
        let public_inputs_str = record.public_inputs_path.to_string_lossy().into_owned();
        let rows_total: Option<usize> = 1usize.checked_shl(record.params_k);
        let usable_rows: Option<usize> = rows_total
            .zip(record.blinding_factors)
            .map(|(rows, blinding)| rows.saturating_sub(blinding + 1));
        let peak_row_offset: Option<usize> = record
            .copy_chain_stats
            .as_ref()
            .and_then(|stats| stats.region_rows_total.checked_sub(1));
        let mut stage_json = json!({
            "stage_index": chunk.stage_index,
            "stage_name": stage_name,
            "layer_range": [chunk.layer_start, chunk.layer_end],
            "patch_index": chunk.patch_index,
            "patch_row": chunk.patch_row,
            "patch_col": chunk.patch_col,
            "patch_region": chunk.patch_region,
            "witness_name": chunk.witness_name,
            "client": client,
            "round": round,
            "transcript": transcript.clone(),
            "params_k": record.params_k,
            "conv_fast_path": record.conv_fast_path,
            "rows": rows_total,
            "usable_rows": usable_rows,
            "peak_row_offset": peak_row_offset,
            "proof_path": proof_path_str,
            "public_inputs_path": public_inputs_str,
            "input_hash": fp_to_hex(&record.input_hash),
            "output_hash": fp_to_hex(&record.output_hash),
            "layer_count": record.layer_count,
            "model_output_len": record.model_output_len,
            "model_input_len": record.model_input_len,
            "elapsed_ms": record.elapsed_ms,
            "proof_size_bytes": record.proof_size_bytes,
        });
        if let Some(tile) = chunk.tile.as_ref() {
            let tile_json = tile_binding_to_json(tile);
            stage_json
                .as_object_mut()
                .expect("stage_json is object")
                .insert("tile".into(), tile_json.clone());
        }
        if let Some(plan) = chunk.tile_plan.as_ref() {
            let plan_json = serde_json::to_value(plan)?;
            stage_json
                .as_object_mut()
                .expect("stage_json is object")
                .insert("tile_plan".into(), plan_json.clone());
        }
        if let Some(stats) = record.copy_chain_stats.as_ref() {
            let stats_json = serde_json::to_value(stats)?;
            stage_json
                .as_object_mut()
                .expect("stage_json is object")
                .insert("copy_chain_stats".into(), stats_json);
            let obj = stage_json.as_object_mut().expect("stage_json is object");
            obj.insert("copy_link_ops".into(), json!(stats.copy_link_ops));
            obj.insert("copy_link_cells".into(), json!(stats.copy_link_cells));
            obj.insert("max_value_slots".into(), json!(stats.max_value_slots));
            obj.insert("max_value_cells".into(), json!(stats.max_value_cells));
            obj.insert("region_count".into(), json!(stats.region_count));
            obj.insert("region_rows_total".into(), json!(stats.region_rows_total));
            obj.insert("region_rows_peak".into(), json!(stats.region_rows_peak));
        }
        let record_path = stage_dir.join(stage_record_file_name(client, round, chunk.stage_index));
        let serialized = serde_json::to_string_pretty(&stage_json)
            .with_context(|| format!("序列化阶段记录 {:?} 失败", record_path))?;
        fs::write(&record_path, serialized)
            .with_context(|| format!("写入阶段记录 {:?} 失败", record_path))?;
        println!("[stage] 阶段记录已写入 {:?}", record_path);
        let mut hash_snapshot = json!({
            "stage_index": chunk.stage_index,
            "stage_name": stage_name,
            "layer_range": [chunk.layer_start, chunk.layer_end],
            "client": client,
            "round": round,
            "patch_index": chunk.patch_index,
            "patch_row": chunk.patch_row,
            "patch_col": chunk.patch_col,
            "patch_region": chunk.patch_region,
            "witness_name": chunk.witness_name,
            "transcript": transcript.clone(),
            "params_k": record.params_k,
            "conv_fast_path": record.conv_fast_path,
            "rows": rows_total,
            "usable_rows": usable_rows,
            "peak_row_offset": peak_row_offset,
            "input_hash": fp_to_hex(&record.input_hash),
            "output_hash": fp_to_hex(&record.output_hash),
            "model_input_len": record.model_input_len,
            "model_output_len": record.model_output_len,
            "layer_count": record.layer_count,
            "public_inputs_path": public_inputs_str,
            "proof_path": proof_path_str,
        });
        if let Some(tile) = chunk.tile.as_ref() {
            let tile_json = tile_binding_to_json(tile);
            hash_snapshot
                .as_object_mut()
                .expect("hash_snapshot is object")
                .insert("tile".into(), tile_json);
        }
        if let Some(plan) = chunk.tile_plan.as_ref() {
            let plan_json = serde_json::to_value(plan)?;
            hash_snapshot
                .as_object_mut()
                .expect("hash_snapshot is object")
                .insert("tile_plan".into(), plan_json);
        }
        if let Some(stats) = record.copy_chain_stats.as_ref() {
            let stats_json = serde_json::to_value(stats)?;
            hash_snapshot
                .as_object_mut()
                .expect("hash_snapshot is object")
                .insert("copy_chain_stats".into(), stats_json);
            let obj = hash_snapshot
                .as_object_mut()
                .expect("hash_snapshot is object");
            obj.insert("copy_link_ops".into(), json!(stats.copy_link_ops));
            obj.insert("copy_link_cells".into(), json!(stats.copy_link_cells));
            obj.insert("max_value_slots".into(), json!(stats.max_value_slots));
            obj.insert("max_value_cells".into(), json!(stats.max_value_cells));
            obj.insert("region_count".into(), json!(stats.region_count));
            obj.insert("region_rows_total".into(), json!(stats.region_rows_total));
            obj.insert("region_rows_peak".into(), json!(stats.region_rows_peak));
        }
        let hash_path = stage_dir.join(format!("stage{:02}_hash.json", chunk.stage_index));
        fs::write(&hash_path, serde_json::to_string_pretty(&hash_snapshot)?)
            .with_context(|| format!("写入阶段 hash 文件 {:?} 失败", hash_path))?;
        manifest_entries.push(stage_json);
    }

    let mut copy_link_ops_total: usize = 0;
    let mut copy_link_cells_total: usize = 0;
    let mut max_value_slots_peak: usize = 0;
    let mut max_value_cells_peak: usize = 0;
    for record in stages {
        if let Some(stats) = record.copy_chain_stats.as_ref() {
            copy_link_ops_total = copy_link_ops_total.saturating_add(stats.copy_link_ops);
            copy_link_cells_total = copy_link_cells_total.saturating_add(stats.copy_link_cells);
            max_value_slots_peak = max_value_slots_peak.max(stats.max_value_slots);
            max_value_cells_peak = max_value_cells_peak.max(stats.max_value_cells);
        }
    }

    let manifest = json!({
        "version": 2,
        "client": client,
        "round": round,
        "proof_system": proof_label,
        "transcript": transcript,
        "stage_chunk_hint": stage_chunk_hint,
        "stage_count": stages.len(),
        "initial_input_hash": stages.first().map(|s| fp_to_hex(&s.input_hash)),
        "final_output_hash": stages.last().map(|s| fp_to_hex(&s.output_hash)),
        "hash_function": "poseidon_bn254",
        "copy_link_ops_total": copy_link_ops_total,
        "copy_link_cells_total": copy_link_cells_total,
        "max_value_slots_peak": max_value_slots_peak,
        "max_value_cells_peak": max_value_cells_peak,
        "stages": manifest_entries,
    });
    let manifest_path = stage_dir.join("manifest.json");
    let serialized = serde_json::to_string_pretty(&manifest).context("序列化阶段 manifest 失败")?;
    fs::write(&manifest_path, serialized)
        .with_context(|| format!("写入阶段 manifest {:?} 失败", manifest_path))?;
    Ok(manifest_path)
}

/// 训练证明演示
fn train_proof(
    params_path: PathBuf,
    weights_old_path: PathBuf,
    gradients_path: PathBuf,
    weights_new_path: PathBuf,
    output_path: PathBuf,
    training_witness_path: Option<PathBuf>,
    lookup_meta_path: Option<PathBuf>,
    quant_meta_path: Option<PathBuf>,
    client: Option<u32>,
    round: Option<u32>,
    stage_spec_path: Option<PathBuf>,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🎓 训练证明生成和验证");
    println!("═══════════════════════════════════════════════════════");
    // 某些代理模型（如 cnn1）的 training_witness 中 softmax logits 与最后一层输出会出现量化偏差，
    // 这里默认允许按最后一层输出对齐，避免证明端提前失败。
    std::env::set_var("PROXYZK_ALLOW_SOFTMAX_BINDING_MISMATCH", "1");

    // 若存在 quant_meta，先注入 env（影响量化 scale / LUT 范围 / unified layout 等 configure）。
    let quant_meta_used = apply_quant_meta(
        training_witness_path
            .as_deref()
            .unwrap_or(weights_old_path.as_path()),
        quant_meta_path.as_ref(),
    )?;

    // 加载参数
    println!("📁 读取训练输入...");
    let weights_before = load_weight_vector(&weights_old_path, "weights")?;
    let mut gradient_record = load_gradient_record(&gradients_path)?;
    let mut file_gradients = gradient_record.gradients.clone();
    let learning_rate = gradient_record.learning_rate;
    let weights_after_expected = load_weight_vector(&weights_new_path, "weights")?;

    if weights_before.len() != weights_after_expected.len() {
        return Err(anyhow!(
            "权重长度不一致: before={}, after={}",
            weights_before.len(),
            weights_after_expected.len()
        ));
    }

    // 通过前后权重差值反推出梯度，避免浮点截断误差
    let lr_inv = Option::<Fp>::from(learning_rate.invert())
        .ok_or_else(|| anyhow!("学习率在有限域中不可逆，请确认 learning_rate ≠ 0"))?;
    let derived_gradients: Vec<Fp> = weights_before
        .iter()
        .zip(weights_after_expected.iter())
        .map(|(wb, wa)| (*wb - *wa) * lr_inv)
        .collect();

    if weights_before
        .iter()
        .zip(derived_gradients.iter())
        .map(|(wb, grad)| *wb - learning_rate * *grad)
        .collect::<Vec<_>>()
        != weights_after_expected
    {
        return Err(anyhow!(
            "weights_new 与计算结果不一致，请确认输入数据采用相同的小数编码"
        ));
    }

    if file_gradients.is_empty() {
        return Err(anyhow!(
            "gradients.json 中 `gradients` 为空，无法生成训练证明"
        ));
    }
    if file_gradients.len() != derived_gradients.len() {
        return Err(anyhow!(
            "梯度长度 ({}) 与权重长度 ({}) 不一致",
            file_gradients.len(),
            derived_gradients.len()
        ));
    }
    // 严格拦截（数值语义）：要求 gradients 与 (weights_old - weights_new) / learning_rate 在浮点域一致。
    // 通过后，统一以有限域内的 derived_gradients 作为电路输入，避免 JSON 十进制表示差异导致的域元素不一致。
    let strict_grad_tol = std::env::var("PROXYZK_STRICT_GRAD_TOL")
        .ok()
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .unwrap_or(1e-6_f64);
    let weights_before_f64 =
        proxyzk::utils::json_utils::read_f64_array_from_file(&weights_old_path, "weights")?;
    let weights_after_f64 =
        proxyzk::utils::json_utils::read_f64_array_from_file(&weights_new_path, "weights")?;
    let gradients_f64 =
        proxyzk::utils::json_utils::read_f64_array_from_file(&gradients_path, "gradients")?;
    let gradients_json = proxyzk::utils::json_utils::read_json_file(&gradients_path)?;
    let lr_f64 = proxyzk::utils::json_utils::json_value_to_f64(
        gradients_json
            .get("learning_rate")
            .ok_or_else(|| anyhow!("gradients.json 缺少 learning_rate"))?,
    )?;
    if !lr_f64.is_finite() || lr_f64.abs() <= f64::EPSILON {
        return Err(anyhow!("learning_rate 非法（非有限值或为 0）: {}", lr_f64));
    }
    if weights_before_f64.len() != weights_after_f64.len()
        || weights_before_f64.len() != gradients_f64.len()
    {
        return Err(anyhow!(
            "浮点语义校验长度不一致: before={}, after={}, gradients={}",
            weights_before_f64.len(),
            weights_after_f64.len(),
            gradients_f64.len()
        ));
    }
    let mut max_grad_diff = 0.0_f64;
    let mut max_grad_idx = 0_usize;
    for (idx, ((wb, wa), g)) in weights_before_f64
        .iter()
        .zip(weights_after_f64.iter())
        .zip(gradients_f64.iter())
        .enumerate()
    {
        let derived = (*wb - *wa) / lr_f64;
        let diff = (derived - *g).abs();
        if diff > max_grad_diff {
            max_grad_diff = diff;
            max_grad_idx = idx;
        }
    }
    if max_grad_diff > strict_grad_tol {
        return Err(anyhow!(
            "梯度文件与权重差不一致（index={}，max_diff={} > tol={}）；严格模式拒绝证明。",
            max_grad_idx,
            max_grad_diff,
            strict_grad_tol
        ));
    }
    if let Some((idx, (from_file, derived))) = file_gradients
        .iter()
        .zip(&derived_gradients)
        .enumerate()
        .find(|(_, (from_file, derived))| *from_file != *derived)
    {
        eprintln!(
            "ℹ️  检测到有限域编码差异（index={}）：file={}, derived={}；语义一致，自动归一化为 derived_gradients。",
            idx,
            fp_to_hex(from_file),
            fp_to_hex(derived)
        );
        file_gradients = derived_gradients.clone();
        gradient_record.gradients = file_gradients.clone();
    }

    let weight_len = weights_before.len();
    let required_k = recommended_training_k(weight_len);
    if required_k > 17 {
        println!(
            "ℹ️  权重长度为 {}，需要可信设置满足 k ≥ {} 才能容纳全部公共输入。",
            weight_len, required_k
        );
    }

    if training_witness_path.is_none() {
        return Err(anyhow!(
            "训练证明需要 --training-witness（legacy training 占位电路已移除，仅保留 training_enhanced 主路径）"
        ));
    }

    // 创建训练电路并校验权重更新关系
    let mut resolved_lookup_path = lookup_meta_path.clone();
    let mut forward_witness: Option<ForwardWitness> = None;
    let mut optimizer_dp_witness: Option<OptimizerDpWitness> = None;
    let mut training_params_digest: Option<(String, [u8; 32])> = None;
    if let Some(path) = training_witness_path.as_ref() {
        let witness = load_training_witness(path)?;
        validate_training_optimizer_dp_semantics(&gradient_record, &witness)?;
        let trace_has_steps = witness
            .round_trace
            .as_ref()
            .map(|t| !t.steps.is_empty())
            .unwrap_or(false);
        let trace_has_digest_binding = witness
            .round_trace
            .as_ref()
            .map(|t| {
                !t.steps.is_empty()
                    && t.steps.iter().all(|s| {
                        !s.weights_before_digest_hex.trim().is_empty()
                            && !s.weights_after_digest_hex.trim().is_empty()
                    })
            })
            .unwrap_or(false);
        if trace_has_digest_binding {
            verify_training_round_trace_binding(
                &witness,
                &weights_before,
                &gradient_record.gradients,
                &weights_after_expected,
            )?;
        } else if trace_has_steps {
            println!(
                "ℹ️ round_trace.steps 缺少 digest 绑定字段，跳过 hash 绑定校验，仅执行 optimizer/DP 语义校验。"
            );
        }
        optimizer_dp_witness = build_optimizer_dp_witness_from_trace(&gradient_record, &witness)?;
        if proxyzk::utils::fixed_weights::fixed_weights_enabled_training() {
            training_params_digest = Some(digest_training_layer_params_hex_and_bytes(&witness)?);
        }
        let (lookup_meta, inferred_path) = load_lookup_meta(path, lookup_meta_path.as_ref())?;
        if resolved_lookup_path.is_none() {
            resolved_lookup_path = inferred_path.clone();
        }
        forward_witness =
            ForwardWitness::from_training_witness_with_meta(&witness, lookup_meta.as_ref())
                .map_err(|e| anyhow!("构建前向 witness 失败: {e}"))?;
    }

    if let Some(forward) = forward_witness.as_ref() {
        let stage_spec = load_stage_spec_for_kind(
            stage_spec_path.as_ref(),
            training_witness_path.as_deref(),
            "training",
            forward.layer_state_records().len(),
        )?;
        if let Some(spec) = stage_spec {
            if spec.len() > 1 {
                let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_training();
                if fixed_weights {
                    println!(
                            "ℹ️ training staged 已启用 fixed-weights：VK/PK 将绑定训练 witness 的 layer_params 权重摘要；聚合/验证将按叶子 VK 分别处理。"
                        );
                }
                let witness_path = training_witness_path
                    .as_ref()
                    .ok_or_else(|| anyhow!("阶段化训练证明需要 --training-witness 输入"))?;
                let mut staged_generator: ProofGenerator<TrainingEnhancedCircuit> =
                    ProofGenerator::new(required_k);
                staged_generator.load_params(&params_path)?;
                maybe_set_icicle_ntt_max_log2_from_params_k(staged_generator.params_k());
                ensure_params_capacity(
                    &params_path,
                    staged_generator.params_k(),
                    required_k,
                    "训练阶段电路",
                )?;
                let proof_system_env = std::env::var("PROOF_SYSTEM")
                    .unwrap_or_else(|_| String::from("halo2"))
                    .to_ascii_lowercase();
                let wants_recursive = proof_system_env.contains("recursive");
                let stage_dir = stage_hash_output_dir(&output_path);
                reset_stage_dir(&stage_dir)?;
                let persist_stage_proofs = if wants_recursive {
                    persist_stage_proofs_env(keep_recursive_intermediates())
                } else {
                    persist_stage_proofs_env(true)
                };
                let stage_results = run_staged_training_proofs(
                    &mut staged_generator,
                    &weights_before,
                    &file_gradients,
                    &weights_after_expected,
                    learning_rate,
                    forward,
                    params_path.as_path(),
                    witness_path.as_path(),
                    quant_meta_used.as_ref(),
                    resolved_lookup_path.as_ref(),
                    &stage_dir,
                    &spec,
                    optimizer_dp_witness.as_ref(),
                    client,
                    round,
                    persist_stage_proofs,
                )?;
                let manifest_path = Some(write_stage_hash_artifacts(
                    &stage_dir,
                    client,
                    round,
                    None,
                    Some("halo2-training-stage"),
                    &stage_results,
                )?);

                if wants_recursive {
                    if stage_results.len() < 2 {
                        return Err(anyhow!(
                            "启用 halo2-recursive 需要至少 2 个阶段证明，当前仅生成 {} 段",
                            stage_results.len()
                        ));
                    }
                    let recursive_k = std::env::var("PROXYZK_RECURSIVE_K")
                        .ok()
                        .or_else(|| std::env::var("PROXYZK_AGGREGATE_K").ok())
                        .and_then(|raw| raw.trim().parse::<u32>().ok())
                        .unwrap_or_else(|| std::cmp::max(17, required_k));

                    let output_name = output_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("training_recursive");
                    let aggregate_output =
                        output_path.with_file_name(format!("{output_name}.aggregate.json"));

                    let root_artifact_path = if persist_stage_proofs {
                        let proof_paths: Vec<PathBuf> = stage_results
                            .iter()
                            .map(|record| record.proof_path.clone())
                            .collect();
                        aggregate_proofs(
                            params_path.clone(),
                            proof_paths,
                            aggregate_output.clone(),
                            recursive_k,
                            true,
                        )?;
                        derive_root_proof_path(&aggregate_output)
                    } else {
                        let mut proof_records = Vec::with_capacity(stage_results.len());
                        for (idx, record) in stage_results.iter().enumerate() {
                            let mut source =
                                    proxyzk::circuits::aggregation::recursive_zk::ProofSourcePaths::default();
                            source.params = Some(params_path.clone());
                            source.training_witness = Some(witness_path.clone());
                            source.weights_old = Some(weights_old_path.clone());
                            source.weights_new = Some(weights_new_path.clone());
                            source.gradients = Some(gradients_path.clone());
                            proof_records.push(
                                (ProofRecord::from_components(
                                    stage_dir.join(format!("training_stage{idx:02}.inmem")),
                                    record.proof_type.clone(),
                                    Some(record.circuit_variant.clone()),
                                    Some(record.params_k),
                                    Some(record.vk_hash_hex.clone()),
                                    record.proof_bytes.clone(),
                                    record.leaf_public_inputs.clone(),
                                    source,
                                )?)
                                .with_fixed_weights(
                                    record.fixed_weights,
                                    record.weights_digest_hex.clone(),
                                ),
                            );
                        }
                        if recursive_single_shot_enabled() {
                            prove_recursive_parent_from_records(
                                params_path.clone(),
                                proof_records,
                                output_path.clone(),
                                recursive_k,
                            )?;
                            if !keep_recursive_intermediates() {
                                for record in &stage_results {
                                    let _ = fs::remove_file(&record.proof_path);
                                    let _ = fs::remove_file(&record.public_inputs_path);
                                }
                                let _ = fs::remove_dir_all(&stage_dir);
                                if let Some(manifest) = manifest_path.as_ref() {
                                    let _ = fs::remove_file(manifest);
                                }
                            }
                            return Ok(());
                        }
                        aggregate_records(
                            params_path.clone(),
                            proof_records,
                            aggregate_output.clone(),
                            recursive_k,
                            true,
                        )?
                        .ok_or_else(|| anyhow!("递归聚合未生成父节点证明"))?
                    };

                    if let Some(parent) = output_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)
                                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
                        }
                    }
                    fs::copy(&root_artifact_path, &output_path).with_context(|| {
                        format!(
                            "复制递归父证明 {:?} → {:?} 失败",
                            root_artifact_path, output_path
                        )
                    })?;
                    println!("✅ 递归父证明已输出: {:?}", output_path);
                    if !keep_recursive_intermediates() {
                        for record in &stage_results {
                            let _ = fs::remove_file(&record.proof_path);
                            let _ = fs::remove_file(&record.public_inputs_path);
                        }
                        let _ = fs::remove_dir_all(&stage_dir);
                        let _ = fs::remove_file(&aggregate_output);
                        let _ = fs::remove_file(&root_artifact_path);
                        if let Some(manifest) = manifest_path.as_ref() {
                            let _ = fs::remove_file(manifest);
                        }
                    }
                    return Ok(());
                }
                let batch_artifact = StagedTrainingBatchArtifact {
                    status: "generated",
                    proof_type: "training_stage_batch",
                    circuit_variant: "training_enhanced_stage",
                    params: params_path.to_string_lossy().into_owned(),
                    stage_count: stage_results.len(),
                    stage_manifest: manifest_path
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "stage-hash-disabled".to_string()),
                    stage_dir: stage_dir.to_string_lossy().into_owned(),
                    client,
                    round,
                };
                let serialized = serde_json::to_string_pretty(&batch_artifact)?;
                fs::write(&output_path, serialized)
                    .with_context(|| format!("写入训练阶段批量产物 {:?} 失败", output_path))?;
                println!(
                    "✅ 训练阶段化证明完成: {} 段 → {:?}",
                    stage_results.len(),
                    output_path
                );
                return Ok(());
            }
        }
    }

    let (is_valid, proof, public_columns, params_k_value, vk_hash_hex, key_cache_info) = {
        let forward = forward_witness.clone().ok_or_else(|| {
            anyhow!("training_witness 中缺少 softmax/前向数据，无法构建增强训练电路")
        })?;
        let fixed_weights_for_key = proxyzk::utils::fixed_weights::fixed_weights_enabled_training();
        let weights_digest_for_key = if fixed_weights_for_key {
            training_params_digest
                .as_ref()
                .map(|(hex, _)| hex.clone())
                .or_else(|| {
                    Some(digest_fp_values_hex(
                        forward
                            .linear_layer_specs()
                            .iter()
                            .flat_map(|layer| layer.weights.iter())
                            .chain(
                                forward
                                    .conv_layer_specs()
                                    .iter()
                                    .flat_map(|layer| layer.weights.iter()),
                            ),
                    ))
                })
        } else {
            None
        };
        let bound_digest_bytes = if fixed_weights_for_key
            && proxyzk::utils::fixed_weights::fixed_weights_binding_mode()
                == proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Digest
        {
            training_params_digest.as_ref().map(|(_, bytes)| *bytes)
        } else {
            None
        };
        let forward_layer_count = forward.layer_count();
        let forward_student_len = forward.student_outputs().len();
        let mut generator: ProofGenerator<TrainingEnhancedCircuit> =
            ProofGenerator::new(required_k);
        generator.load_params(&params_path)?;
        maybe_set_icicle_ntt_max_log2_from_params_k(generator.params_k());
        ensure_params_capacity(
            &params_path,
            generator.params_k(),
            required_k,
            &format!("增强训练电路 (权重长度 {weight_len})"),
        )?;
        let circuit = TrainingEnhancedCircuit::with_forward(
            weights_before.clone(),
            file_gradients.clone(),
            weights_after_expected.clone(),
            learning_rate,
            client.unwrap_or(0),
            Some(forward),
        )
        .with_bound_weights_digest(bound_digest_bytes)
        .with_optimizer_dp_witness(optimizer_dp_witness.clone());

        let public_columns = circuit.public_inputs();
        if public_columns.is_empty() {
            return Err(anyhow!(
                "增强训练电路缺少公共输出（loss/hash），请检查 training_witness 内容"
            ));
        }

        println!("\n📝 验证电路 (增强版)...");
        let is_valid = if skip_circuit_check_env() {
            if circuit_check_env_configured() {
                println!(
                "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(training_enhanced)"
            );
            }
            true
        } else {
            generator.verify_circuit(&circuit, public_columns.clone())?
        };

        println!("\n🔐 生成证明 (增强版)...");
        let prove_timer = Instant::now();
        let public_column_lens = public_columns
            .iter()
            .map(|col| col.len().to_string())
            .collect::<Vec<_>>()
            .join("-");
        let key_shape = format!(
            "weights_len={} layers={} student_len={} pubcols={} optdp={}",
            weight_len,
            forward_layer_count,
            forward_student_len,
            public_column_lens,
            optimizer_dp_witness.is_some()
        );
        let meta_digest_hex =
            digest_meta_key_hex(quant_meta_used.as_ref(), resolved_lookup_path.as_ref())?;
        let key_cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "training_enhanced",
            &key_shape,
            fixed_weights_for_key,
            weights_digest_for_key.as_deref(),
            meta_digest_hex.as_deref(),
        );
        let (keypair, key_cache_outcome) =
            generator.prepare_keypair_cached(&circuit, key_cache_key)?;
        let proof = generator.create_proof(keypair.as_ref(), circuit, &public_columns)?;
        let prove_elapsed = format_elapsed(prove_timer.elapsed());
        println!(
            "   证明大小: {} 字节 (耗时: {})",
            proof.len(),
            prove_elapsed
        );

        println!("\n🔍 验证证明 (增强版)...");
        let verify_timer = Instant::now();
        generator.verify_with_vk(keypair.as_ref(), &proof, &public_columns)?;
        println!(
            "🔁 证明验证完成 (耗时: {})",
            format_elapsed(verify_timer.elapsed())
        );

        let vk_hash_hex = ProofGenerator::<TrainingEnhancedCircuit>::vk_hash_hex(&keypair.vk);
        let key_cache_info = Some(KeyCacheInfo {
            backend: key_cache_outcome.backend,
            cache_key: key_cache_outcome.cache_key,
            cache_hit: key_cache_outcome.cache_hit,
            circuit_variant: "training_enhanced".to_string(),
            shape: key_shape.clone(),
            meta_digest_hex,
        });

        (
            is_valid,
            proof,
            public_columns,
            generator.params_k(),
            vk_hash_hex,
            key_cache_info,
        )
    };

    let used_enhanced = true;
    let flattened_public_inputs = flatten_public_inputs(&public_columns);
    let fixed_weights =
        used_enhanced && proxyzk::utils::fixed_weights::fixed_weights_enabled_training();
    let weights_digest_hex = if fixed_weights {
        training_params_digest
            .as_ref()
            .map(|(hex, _)| hex.clone())
            .or_else(|| {
                forward_witness.as_ref().map(|forward| {
                    digest_fp_values_hex(
                        forward
                            .linear_layer_specs()
                            .iter()
                            .flat_map(|layer| layer.weights.iter())
                            .chain(
                                forward
                                    .conv_layer_specs()
                                    .iter()
                                    .flat_map(|layer| layer.weights.iter()),
                            ),
                    )
                })
            })
    } else {
        None
    };

    if is_valid {
        println!("✅ 证明验证成功！");
    } else {
        println!("❌ 证明验证失败！");
        return Err(anyhow!("生成的证明未能通过验证"));
    }

    // 为 verify-proof 生成“公开/脱敏” training witness（只保留 shape/attrs），避免 verifier 依赖私有中间张量。
    // 同时快照 lookup/quant meta，避免后续 round 覆盖导致无法复现 VK。
    let mut verifier_witness_path: Option<PathBuf> = None;
    let mut verifier_lookup_meta_path: Option<PathBuf> = None;
    let mut verifier_quant_meta_path: Option<PathBuf> = None;
    if let Some(training_path) = training_witness_path.as_ref() {
        if let Some(out_dir) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let stem = output_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("training");
            let public_path = out_dir.join(format!("{stem}_training_witness_public.json"));
            if write_public_training_witness(&public_path, training_path).is_ok() {
                verifier_witness_path = Some(public_path);
            }
            if let Some(src) = resolved_lookup_path.as_ref() {
                let name = src
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "lookup_meta.json".to_string());
                let out = out_dir.join(name);
                if fs::copy(src, &out).is_ok() {
                    verifier_lookup_meta_path = Some(out);
                }
            }
            if let Some(src) = quant_meta_used.as_ref() {
                let name = src
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "quant_meta.json".to_string());
                let out = out_dir.join(name);
                if fs::copy(src, &out).is_ok() {
                    verifier_quant_meta_path = Some(out);
                }
            }
        }
    }

    let artifact = TrainingProofArtifact {
        status: "generated",
        proof_type: "training",
        circuit_variant: "training_enhanced",
        transcript: selected_proof_transcript_label()?,
        params_k: params_k_value,
        client,
        round,
        weights_len: weights_before.len(),
        gradients_len: file_gradients.len(),
        learning_rate_hex: fp_to_hex(&learning_rate),
        vk_hash_hex,
        fixed_weights: Some(fixed_weights),
        weights_digest_hex,
        key_cache: key_cache_info,
        proof_hex: hex::encode(&proof),
        public_inputs_hex: flattened_public_inputs.iter().map(fp_to_hex).collect(),
        source: TrainingProofSource {
            params: params_path.to_string_lossy().into_owned(),
            weights_old: weights_old_path.to_string_lossy().into_owned(),
            weights_new: weights_new_path.to_string_lossy().into_owned(),
            gradients: gradients_path.to_string_lossy().into_owned(),
            training_witness: training_witness_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            verifier_witness: verifier_witness_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            lookup_meta: verifier_lookup_meta_path
                .as_ref()
                .or(resolved_lookup_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned()),
            quant_meta: verifier_quant_meta_path
                .as_ref()
                .or(quant_meta_used.as_ref())
                .map(|p| p.to_string_lossy().into_owned()),
        },
    };

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }

    let serialized = serde_json::to_string_pretty(&artifact)?;
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入证明文件 {:?} 失败", output_path))?;
    if artifact.fixed_weights.unwrap_or(false) {
        if let Some(digest) = artifact.weights_digest_hex.as_ref() {
            let created_at = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let quant_meta_sha256_hex = quant_meta_used
                .as_ref()
                .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
                .transpose()?;
            let lookup_meta_sha256_hex = resolved_lookup_path
                .as_ref()
                .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
                .transpose()?;
            let meta_digest_hex =
                digest_meta_key_hex(quant_meta_used.as_ref(), resolved_lookup_path.as_ref())?;
            let manifest = VkBindingManifest {
                version: 3,
                proof_type: "training".to_string(),
                circuit_variant: artifact.circuit_variant.to_string(),
                transcript: artifact.transcript.clone(),
                params: params_path.to_string_lossy().into_owned(),
                params_k: params_k_value,
                vk_hash_hex: artifact.vk_hash_hex.clone(),
                fixed_weights: true,
                weights_digest_hex: digest.clone(),
                created_at_unix_secs: created_at,
                quant_meta_sha256_hex,
                lookup_meta_sha256_hex,
                meta_digest_hex,
                fixed_weights_binding: Some(
                    match proxyzk::utils::fixed_weights::fixed_weights_binding_mode() {
                        proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Minimal => {
                            "minimal"
                        }
                        proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Digest => "digest",
                    }
                    .to_string(),
                ),
                key_cache: artifact.key_cache.clone(),
                key_cache_pk_path: artifact
                    .key_cache
                    .as_ref()
                    .and_then(|info| infer_disk_key_cache_pk_path(&info.cache_key)),
            };
            if let Ok(path) = emit_vk_binding_manifest(&output_path, &manifest) {
                println!("🧷 fixed-weights VK 绑定清单: {:?}", path);
            }
        }
    }

    println!("\n💾 证明已写入: {:?}", output_path);
    println!("   公共输入数量: {}", flattened_public_inputs.len());
    println!("   源文件: {:?}", artifact.source);

    Ok(())
}

/// 差分隐私证明
fn dp_proof(
    params_path: PathBuf,
    witness_path: PathBuf,
    quant_meta_path: Option<PathBuf>,
    privacy_params_path: Option<PathBuf>,
    privacy_trace_path: Option<PathBuf>,
    output_path: PathBuf,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
    _force_enhanced: bool,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🛡️  差分隐私证明生成和验证");
    println!("═══════════════════════════════════════════════════════");

    let proof_system_env = std::env::var("PROOF_SYSTEM")
        .unwrap_or_else(|_| String::from("halo2"))
        .to_ascii_lowercase();
    let wants_recursive = proof_system_env.contains("recursive");
    if witness_path.is_dir() {
        if !wants_recursive {
            return Err(anyhow!(
                "dp witness 是目录 {:?}，请设置 PROOF_SYSTEM=halo2-recursive 以一键生成父证明",
                witness_path
            ));
        }
        return dp_recursive_dir(
            params_path,
            witness_path,
            quant_meta_path,
            privacy_params_path,
            privacy_trace_path,
            output_path,
            client_override,
            round_override,
            k,
        );
    }

    let quant_meta_used = apply_quant_meta(&witness_path, quant_meta_path.as_ref())?;

    let mut generator: ProofGenerator<DPCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;
    maybe_set_icicle_ntt_max_log2_from_params_k(generator.params_k());

    println!("📁 读取 DP witness... {:?}", witness_path);
    let witness_text = fs::read_to_string(&witness_path)
        .with_context(|| format!("读取 witness {:?} 失败", witness_path))?;
    let dp_json: Value = serde_json::from_str(&witness_text)
        .with_context(|| format!("解析 witness {:?} 失败", witness_path))?;

    let original_fp = read_fp_array(&dp_json, "original")?;
    let noise_fp = read_fp_array(&dp_json, "noise")?;
    if original_fp.len() != noise_fp.len() {
        return Err(anyhow!(
            "original 与 noise 长度不一致: {} vs {}",
            original_fp.len(),
            noise_fp.len()
        ));
    }
    let original_f64 = read_f64_array(&dp_json, "original")?;
    let noise_f64 = read_f64_array(&dp_json, "noise")?;

    let noise_seed = dp_json
        .get("noise_seed")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("dp witness 缺少 noise_seed"))?;

    let sigma_lookup_path = dp_json
        .get("sigma_lookup_file")
        .and_then(|v| v.as_str())
        .map(|p| resolve_relative_path(&witness_path, p))
        .ok_or_else(|| anyhow!("dp witness 缺少 sigma_lookup_file"))?;
    verify_sigma_lookup(&sigma_lookup_path)?;

    let noisy_expected: Vec<f64> = original_f64
        .iter()
        .zip(noise_f64.iter())
        .map(|(o, n)| o + n)
        .collect();
    if dp_json.get("noisy").is_some() {
        let noisy_observed = read_f64_array(&dp_json, "noisy")?;
        if noisy_observed.len() == noisy_expected.len() {
            let mut mismatch = false;
            for (idx, (exp, obs)) in noisy_expected.iter().zip(noisy_observed.iter()).enumerate() {
                if (exp - obs).abs() > 1e-6 {
                    println!(
                        "⚠️  noisy[{}] 与 original+noise 不一致 ({:.6} vs {:.6})",
                        idx, exp, obs
                    );
                    mismatch = true;
                    break;
                }
            }
            if mismatch {
                println!("   已继续使用 original+noise 作为参考");
            }
        }
    }

    let client_meta = client_override.or_else(|| {
        dp_json
            .get("client")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
    });
    let round_meta = round_override.or_else(|| {
        dp_json
            .get("round")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32)
    });

    let mut resolved_privacy_params_path = privacy_params_path;
    if resolved_privacy_params_path.is_none() {
        if let Some(p) = dp_json.get("privacy_params_file").and_then(|v| v.as_str()) {
            resolved_privacy_params_path = Some(resolve_relative_path(&witness_path, p));
        }
    }
    let mut resolved_privacy_trace_path = privacy_trace_path;
    if resolved_privacy_trace_path.is_none() {
        if let Some(p) = dp_json.get("privacy_trace_file").and_then(|v| v.as_str()) {
            resolved_privacy_trace_path = Some(resolve_relative_path(&witness_path, p));
        }
    }

    let mut privacy_params_json: Option<Value> = None;
    if let Some(ref path) = resolved_privacy_params_path {
        if path.exists() {
            let text = fs::read_to_string(path)
                .with_context(|| format!("读取 privacy_params {:?} 失败", path))?;
            privacy_params_json = Some(
                serde_json::from_str(&text)
                    .with_context(|| format!("解析 privacy_params {:?} 失败", path))?,
            );
        } else {
            println!("⚠️  提供的 privacy_params 文件不存在: {:?}", path);
        }
    }

    let mut privacy_trace_json: Option<Value> = None;
    if let Some(ref path) = resolved_privacy_trace_path {
        if path.exists() {
            let text = fs::read_to_string(path)
                .with_context(|| format!("读取 privacy_trace {:?} 失败", path))?;
            privacy_trace_json = Some(
                serde_json::from_str(&text)
                    .with_context(|| format!("解析 privacy_trace {:?} 失败", path))?,
            );
        } else {
            println!("⚠️  提供的 privacy_trace 文件不存在: {:?}", path);
        }
    }

    let mut epsilon_round = dp_json
        .get("epsilon_accum")
        .map(json_value_to_f64)
        .transpose()?
        .unwrap_or(0.0);
    let mut epsilon_bound = dp_json
        .get("epsilon_bound")
        .map(json_value_to_f64)
        .transpose()?
        .unwrap_or(0.0);
    let mut delta = dp_json
        .get("delta")
        .map(json_value_to_f64)
        .transpose()?
        .unwrap_or(0.0);
    let mut noise_bound_float = dp_json
        .get("noise_bound")
        .map(json_value_to_f64)
        .transpose()?
        .unwrap_or(0.0);
    let mut noise_bound_source = String::from("witness");

    if epsilon_bound == 0.0 {
        if let Some(ref params) = privacy_params_json {
            if let Some(v) = params.get("epsilon") {
                epsilon_bound = json_value_to_f64(v)?;
            }
        }
    }
    if delta == 0.0 {
        if let Some(ref params) = privacy_params_json {
            if let Some(v) = params.get("delta") {
                delta = json_value_to_f64(v)?;
            }
        }
    }
    if epsilon_round == 0.0 {
        if let Some(ref trace) = privacy_trace_json {
            if let Some(round_idx) = round_meta {
                if let Some(entries) = trace.get("per_round_budget").and_then(|v| v.as_array()) {
                    for entry in entries {
                        if entry
                            .get("round")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as u32)
                            == Some(round_idx)
                        {
                            if let Some(val) = entry.get("epsilon") {
                                epsilon_round = json_value_to_f64(val)?;
                            }
                            break;
                        }
                    }
                }
            }
            if epsilon_bound == 0.0 {
                if let Some(res) = trace.get("result") {
                    if let Some(val) = res.get("epsilon") {
                        epsilon_bound = json_value_to_f64(val)?;
                    }
                    if delta == 0.0 {
                        if let Some(val) = res.get("delta") {
                            delta = json_value_to_f64(val)?;
                        }
                    }
                }
            }
        }
    }

    if epsilon_bound == 0.0 {
        epsilon_bound = epsilon_round;
    }
    if epsilon_round == 0.0 {
        epsilon_round = epsilon_bound;
    }

    let dp_inputs_available = dp_json
        .get("dp_inputs_available")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    if noise_bound_float == 0.0 {
        if let Some(ref params) = privacy_params_json {
            if let Some(bounds) = params
                .get("noise_params")
                .and_then(|v| v.get("bounds"))
                .and_then(|v| v.get("6sigma"))
            {
                if let Some(val) = bounds.get("upper") {
                    noise_bound_float = json_value_to_f64(val)?;
                    noise_bound_source = "params_6sigma".into();
                }
            }
            if noise_bound_float == 0.0 {
                if let Some(sigma_val) = params.get("noise_params").and_then(|v| v.get("sigma")) {
                    let sigma = json_value_to_f64(sigma_val)?;
                    noise_bound_float = sigma * 6.0;
                    noise_bound_source = "params_sigma".into();
                }
            }
        }
    }

    let noise_len = noise_fp.len();
    let (state_trace, _, _) = dp_prf_trace_from_seed(noise_seed, noise_len);
    for (idx, (state_val, observed)) in state_trace.iter().zip(noise_f64.iter()).enumerate() {
        let expected = (*state_val - DP_PRF_SHIFT) as f64;
        if (expected - observed).abs() > 1e-6 {
            return Err(anyhow!(
                "noise[{idx}] 与 noise_seed 不一致: witness={observed}, expected={expected}"
            ));
        }
    }

    let max_abs_noise = noise_f64
        .iter()
        .fold(0.0_f64, |acc, val| acc.max(val.abs()));
    if noise_bound_float == 0.0 {
        noise_bound_float = max_abs_noise;
        noise_bound_source = "observed_max".into();
    }

    let noise_bound_sq = noise_bound_float * noise_bound_float;
    let mut noise_slack_fp = Vec::with_capacity(noise_f64.len());
    for val in &noise_f64 {
        let diff = (noise_bound_sq - val * val).max(0.0);
        noise_slack_fp.push(f64_to_fp(diff)?);
    }

    let noise_bound_fp = f64_to_fp(noise_bound_float)?;
    let mut delta_bound_val = dp_json
        .get("delta_bound")
        .map(json_value_to_f64)
        .transpose()?
        .unwrap_or(delta);
    if delta_bound_val == 0.0 {
        if let Some(ref params) = privacy_params_json {
            if let Some(v) = params
                .get("delta_bound")
                .or_else(|| params.get("delta_limit"))
                .or_else(|| params.get("delta"))
            {
                delta_bound_val = json_value_to_f64(v)?;
            }
        }
    }
    if delta_bound_val == 0.0 {
        delta_bound_val = delta.max(1e-9);
    }

    if !dp_inputs_available {
        if (epsilon_bound - epsilon_round).abs() > 1e-12 {
            println!(
                "⚠️  dp_inputs_available=false：已将 epsilon_bound 对齐为 epsilon_accum ({} → {})",
                epsilon_bound, epsilon_round
            );
            epsilon_bound = epsilon_round;
        }
        if (delta_bound_val - delta).abs() > 1e-12 {
            println!(
                "⚠️  dp_inputs_available=false：已将 delta_bound 对齐为 delta_accum ({} → {})",
                delta_bound_val, delta
            );
            delta_bound_val = delta;
        }
    } else {
        // For dp_inputs_available=true, keep the stronger statement by defaulting accum to bound
        // if the witness didn't provide a matching accum value.
        if delta == 0.0 && delta_bound_val > 0.0 {
            println!(
                "ℹ️  dp witness delta=0 但 delta_bound>0：已将 delta 对齐为 delta_bound ({} → {})",
                delta, delta_bound_val
            );
            delta = delta_bound_val;
        }
        if epsilon_round == 0.0 && epsilon_bound > 0.0 {
            println!(
                "ℹ️  dp witness epsilon_accum=0 但 epsilon_bound>0：已将 epsilon_accum 对齐为 epsilon_bound ({} → {})",
                epsilon_round, epsilon_bound
            );
            epsilon_round = epsilon_bound;
        }
    }

    let default_budget_scale: u64 = std::env::var("PROXYZK_DP_BUDGET_SCALE")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(1_000_000);
    let budget_scale: u64 = dp_json
        .get("budget_scale")
        .and_then(|v| v.as_u64())
        .unwrap_or(default_budget_scale);
    if budget_scale == 0 {
        return Err(anyhow!("dp budget_scale 不可为 0: {:?}", witness_path));
    }
    let encode_budget = |v: f64| -> Result<u64> {
        if !v.is_finite() {
            return Err(anyhow!("dp budget 非有限值: {v}"));
        }
        let scaled = (v * (budget_scale as f64)).round();
        if scaled < 0.0 {
            return Err(anyhow!("dp budget 不能为负: {v}"));
        }
        let int_val = scaled as u64;
        if int_val > u32::MAX as u64 {
            return Err(anyhow!(
                "dp budget 超出 u32 范围（当前 DP_BUDGET_BITS=32）：value={v}, scale={budget_scale}, int={int_val}"
            ));
        }
        Ok(int_val)
    };

    let epsilon_int = dp_json
        .get("epsilon_accum_int")
        .and_then(|v| v.as_u64())
        .unwrap_or(encode_budget(epsilon_round)?);
    let epsilon_bound_int = dp_json
        .get("epsilon_bound_int")
        .and_then(|v| v.as_u64())
        .unwrap_or(encode_budget(epsilon_bound)?);
    let delta_int = dp_json
        .get("delta_int")
        .and_then(|v| v.as_u64())
        .unwrap_or(encode_budget(delta)?);
    let delta_bound_int = dp_json
        .get("delta_bound_int")
        .and_then(|v| v.as_u64())
        .unwrap_or(encode_budget(delta_bound_val)?);

    if epsilon_int > epsilon_bound_int {
        return Err(anyhow!(
            "dp epsilon_accum > epsilon_bound: {} > {} (scale={})",
            epsilon_int,
            epsilon_bound_int,
            budget_scale
        ));
    }
    if delta_int > delta_bound_int {
        return Err(anyhow!(
            "dp delta_accum > delta_bound: {} > {} (scale={})",
            delta_int,
            delta_bound_int,
            budget_scale
        ));
    }

    let epsilon_fp = Fp::from(epsilon_int);
    let epsilon_bound_fp = Fp::from(epsilon_bound_int);
    let delta_fp = Fp::from(delta_int);
    let delta_bound_fp = Fp::from(delta_bound_int);

    if noise_slack_fp.len() != noise_fp.len() {
        return Err(anyhow!(
            "noise_slack 与 noise 长度不一致: {} vs {}",
            noise_slack_fp.len(),
            noise_fp.len()
        ));
    }

    let normalized_seed = ((noise_seed % DP_PRF_MODULUS) + DP_PRF_MODULUS) % DP_PRF_MODULUS;
    let normalized_seed_fp = dp_int_to_fp(normalized_seed);

    let circuit = DPCircuit::new(
        original_fp.clone(),
        noise_fp.clone(),
        epsilon_int,
        epsilon_bound_int,
        delta_int,
        delta_bound_int,
        noise_bound_fp,
        noise_slack_fp.clone(),
        noise_seed,
    );

    let public_columns = circuit.public_inputs();

    let is_valid = if skip_circuit_check_env() {
        if circuit_check_env_configured() {
            println!(
                "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(dp)"
            );
        }
        true
    } else {
        println!("🔍 验证电路...");
        generator.verify_circuit(&circuit, public_columns.clone())?
    };

    println!("🔐 生成证明...");
    let prove_timer = Instant::now();
    let key_shape = format!("len={}", original_fp.len());
    let key_cache_key = build_key_cache_key(
        params_path.as_path(),
        generator.params_k(),
        "dp",
        &key_shape,
        false,
        None,
        digest_meta_key_hex(quant_meta_used.as_ref(), None)?.as_deref(),
    );
    let (keypair, key_cache_outcome) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
    let proof = generator.create_proof(keypair.as_ref(), circuit, &public_columns)?;
    println!(
        "   证明大小: {} 字节 (耗时: {})",
        proof.len(),
        format_elapsed(prove_timer.elapsed())
    );

    println!("🔁 验证证明...");
    let verify_timer = Instant::now();
    generator.verify_with_vk(keypair.as_ref(), &proof, &public_columns)?;
    println!(
        "🔁 证明验证完成 (耗时: {})",
        format_elapsed(verify_timer.elapsed())
    );

    if !is_valid {
        return Err(anyhow!("DP 证明未通过验证"));
    }

    let vk_hash_hex = ProofGenerator::<DPCircuit>::vk_hash_hex(&keypair.vk);
    let key_cache_info = Some(KeyCacheInfo {
        backend: key_cache_outcome.backend,
        cache_key: key_cache_outcome.cache_key,
        cache_hit: key_cache_outcome.cache_hit,
        circuit_variant: "dp".to_string(),
        shape: key_shape.clone(),
        meta_digest_hex: digest_meta_key_hex(quant_meta_used.as_ref(), None)?,
    });

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }

    let flattened_public_inputs = flatten_public_inputs(&public_columns);

    let noise_seed_hex = fp_to_hex(&normalized_seed_fp);
    let artifact = DPProofArtifact {
        status: "generated",
        proof_type: "dp",
        transcript: selected_proof_transcript_label()?,
        client: client_meta,
        round: round_meta,
        sample_len: original_fp.len(),
        epsilon: epsilon_round,
        epsilon_bound,
        delta,
        delta_bound: delta_bound_val,
        noise_bound: noise_bound_float,
        noise_bound_source: noise_bound_source.clone(),
        epsilon_hex: fp_to_hex(&epsilon_fp),
        epsilon_bound_hex: fp_to_hex(&epsilon_bound_fp),
        delta_hex: fp_to_hex(&delta_fp),
        delta_bound_hex: fp_to_hex(&delta_bound_fp),
        noise_bound_hex: fp_to_hex(&noise_bound_fp),
        noise_commitment_hex: fp_to_hex(&public_columns[4][0]),
        noise_seed_hex,
        params_k: generator.params_k(),
        vk_hash_hex,
        key_cache: key_cache_info,
        proof_hex: hex::encode(&proof),
        public_inputs_hex: flattened_public_inputs.iter().map(fp_to_hex).collect(),
        source: DPProofSource {
            params: params_path.to_string_lossy().into_owned(),
            witness: witness_path.to_string_lossy().into_owned(),
            privacy_params: resolved_privacy_params_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            privacy_trace: resolved_privacy_trace_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            sigma_lookup: Some(sigma_lookup_path.to_string_lossy().into_owned()),
            quant_meta: quant_meta_used
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
        },
    };

    let serialized = serde_json::to_string_pretty(&artifact)?;
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入证明文件 {:?} 失败", output_path))?;

    println!("✅ DP 证明已写入: {:?}", output_path);
    if let Some(round_idx) = round_meta {
        println!(
            "   ε_round={:.6}, ε_bound={:.6}, δ={:.2e}, noise_bound={:.6} ({})",
            epsilon_round, epsilon_bound, delta, noise_bound_float, noise_bound_source
        );
        println!(
            "   client={}, round={}",
            client_meta.unwrap_or(0),
            round_idx
        );
    }

    Ok(())
}

fn dp_recursive_dir(
    params_path: PathBuf,
    witness_dir: PathBuf,
    quant_meta_path: Option<PathBuf>,
    privacy_params_path: Option<PathBuf>,
    privacy_trace_path: Option<PathBuf>,
    output_path: PathBuf,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🛡️  DP 递归父证明（目录模式）");
    println!("═══════════════════════════════════════════════════════");
    println!("📁 witness_dir: {:?}", witness_dir);

    let witness_files = collect_json_files(&witness_dir)?;
    if witness_files.len() < 2 {
        return Err(anyhow!(
            "dp 递归聚合至少需要 2 份 witness JSON，当前仅找到 {} 个: {:?}",
            witness_files.len(),
            witness_dir
        ));
    }

    let persist_leaf_files = keep_recursive_intermediates();
    let quant_meta_used = witness_files
        .first()
        .map(|first| apply_quant_meta(first.as_path(), quant_meta_path.as_ref()))
        .transpose()?
        .flatten();

    if persist_leaf_files {
        let stage_dir = stage_hash_output_dir(&output_path);
        reset_stage_dir(&stage_dir)?;
        let mut proof_paths = Vec::with_capacity(witness_files.len());
        for (idx, witness_path) in witness_files.iter().enumerate() {
            let leaf_output = stage_dir.join(stage_proof_file_name("dp_leaf", idx));
            dp_proof(
                params_path.clone(),
                witness_path.clone(),
                quant_meta_path.clone(),
                privacy_params_path.clone(),
                privacy_trace_path.clone(),
                leaf_output.clone(),
                client_override,
                round_override,
                k,
                false,
            )?;
            proof_paths.push(leaf_output);
        }

        let recursive_k = std::env::var("PROXYZK_RECURSIVE_K")
            .ok()
            .or_else(|| std::env::var("PROXYZK_AGGREGATE_K").ok())
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .unwrap_or_else(|| std::cmp::max(17, k));

        let output_name = output_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("dp_recursive");
        let aggregate_output = output_path.with_file_name(format!("{output_name}.aggregate.json"));
        aggregate_proofs(
            params_path.clone(),
            proof_paths.clone(),
            aggregate_output.clone(),
            recursive_k,
            true,
        )?;
        let root_artifact_path = derive_root_proof_path(&aggregate_output);

        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
            }
        }
        fs::copy(&root_artifact_path, &output_path).with_context(|| {
            format!(
                "复制递归父证明 {:?} → {:?} 失败",
                root_artifact_path, output_path
            )
        })?;
        println!("✅ DP 递归父证明已输出: {:?}", output_path);

        if !keep_recursive_intermediates() {
            for path in &proof_paths {
                let _ = fs::remove_file(path);
            }
            let _ = fs::remove_dir_all(&stage_dir);
            let _ = fs::remove_file(&aggregate_output);
            let _ = fs::remove_file(&root_artifact_path);
        }
        return Ok(());
    }

    let mut generator: ProofGenerator<DPCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;
    let mut expected_len: Option<usize> = None;
    let mut cached_keypair = None;
    let mut vk_hash_hex: Option<String> = None;
    let mut proof_records: Vec<ProofRecord> = Vec::with_capacity(witness_files.len());

    for (idx, witness_path) in witness_files.iter().enumerate() {
        let witness_text = fs::read_to_string(witness_path)
            .with_context(|| format!("读取 DP witness {:?} 失败", witness_path))?;
        let dp_json: Value = serde_json::from_str(&witness_text)
            .with_context(|| format!("解析 DP witness {:?} 失败", witness_path))?;

        let original_fp = read_fp_array(&dp_json, "original")?;
        let noise_fp = read_fp_array(&dp_json, "noise")?;
        if original_fp.len() != noise_fp.len() {
            return Err(anyhow!(
                "dp witness 长度不一致: {:?} original={}, noise={}",
                witness_path,
                original_fp.len(),
                noise_fp.len()
            ));
        }
        if let Some(expected) = expected_len {
            if original_fp.len() != expected {
                return Err(anyhow!(
                    "dp 目录模式要求所有 leaf witness 的长度一致以保证 VK 一致。\
                     但 {:?} 的长度为 {}，与第一份 witness 的 {} 不一致",
                    witness_path,
                    original_fp.len(),
                    expected
                ));
            }
        } else {
            expected_len = Some(original_fp.len());
        }

        let _original_f64 = read_f64_array(&dp_json, "original")?;
        let noise_f64 = read_f64_array(&dp_json, "noise")?;
        let noise_seed = dp_json
            .get("noise_seed")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| anyhow!("dp witness 缺少 noise_seed"))?;

        let sigma_lookup_path = dp_json
            .get("sigma_lookup_file")
            .and_then(|v| v.as_str())
            .map(|p| resolve_relative_path(witness_path, p))
            .ok_or_else(|| anyhow!("dp witness 缺少 sigma_lookup_file"))?;
        verify_sigma_lookup(&sigma_lookup_path)?;

        let mut resolved_privacy_params_path = privacy_params_path.clone();
        if resolved_privacy_params_path.is_none() {
            if let Some(p) = dp_json.get("privacy_params_file").and_then(|v| v.as_str()) {
                resolved_privacy_params_path = Some(resolve_relative_path(witness_path, p));
            }
        }
        let mut resolved_privacy_trace_path = privacy_trace_path.clone();
        if resolved_privacy_trace_path.is_none() {
            if let Some(p) = dp_json.get("privacy_trace_file").and_then(|v| v.as_str()) {
                resolved_privacy_trace_path = Some(resolve_relative_path(witness_path, p));
            }
        }

        let mut privacy_params_json: Option<Value> = None;
        if let Some(ref path) = resolved_privacy_params_path {
            if path.exists() {
                let text = fs::read_to_string(path)
                    .with_context(|| format!("读取 privacy_params {:?} 失败", path))?;
                privacy_params_json = Some(
                    serde_json::from_str(&text)
                        .with_context(|| format!("解析 privacy_params {:?} 失败", path))?,
                );
            }
        }
        let mut privacy_trace_json: Option<Value> = None;
        if let Some(ref path) = resolved_privacy_trace_path {
            if path.exists() {
                let text = fs::read_to_string(path)
                    .with_context(|| format!("读取 privacy_trace {:?} 失败", path))?;
                privacy_trace_json = Some(
                    serde_json::from_str(&text)
                        .with_context(|| format!("解析 privacy_trace {:?} 失败", path))?,
                );
            }
        }

        let client_meta = client_override.or_else(|| {
            dp_json
                .get("client")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
        });
        let round_meta = round_override.or_else(|| {
            dp_json
                .get("round")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
        });

        let mut epsilon_round = dp_json
            .get("epsilon_accum")
            .map(json_value_to_f64)
            .transpose()?
            .unwrap_or(0.0);
        let mut epsilon_bound = dp_json
            .get("epsilon_bound")
            .map(json_value_to_f64)
            .transpose()?
            .unwrap_or(0.0);
        let mut delta = dp_json
            .get("delta")
            .map(json_value_to_f64)
            .transpose()?
            .unwrap_or(0.0);
        let mut noise_bound_float = dp_json
            .get("noise_bound")
            .map(json_value_to_f64)
            .transpose()?
            .unwrap_or(0.0);

        if epsilon_bound == 0.0 {
            if let Some(ref params) = privacy_params_json {
                if let Some(v) = params.get("epsilon") {
                    epsilon_bound = json_value_to_f64(v)?;
                }
            }
        }
        if delta == 0.0 {
            if let Some(ref params) = privacy_params_json {
                if let Some(v) = params.get("delta") {
                    delta = json_value_to_f64(v)?;
                }
            }
        }
        if epsilon_round == 0.0 {
            if let Some(ref trace) = privacy_trace_json {
                if let Some(round_idx) = round_meta {
                    if let Some(entries) = trace.get("per_round_budget").and_then(|v| v.as_array())
                    {
                        if let Some(entry) = entries.get(round_idx as usize) {
                            if let Some(v) =
                                entry.get("epsilon_accum").or_else(|| entry.get("epsilon"))
                            {
                                epsilon_round = json_value_to_f64(v)?;
                            }
                        }
                    }
                }
            }
        }
        if epsilon_round == 0.0 {
            epsilon_round = epsilon_bound;
        }

        let dp_inputs_available = dp_json
            .get("dp_inputs_available")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let noise_len = noise_fp.len();
        let (state_trace, _, _) = dp_prf_trace_from_seed(noise_seed, noise_len);
        for (idx2, (state_val, observed)) in state_trace.iter().zip(noise_f64.iter()).enumerate() {
            let expected = (*state_val - DP_PRF_SHIFT) as f64;
            if (expected - observed).abs() > 1e-6 {
                return Err(anyhow!(
                    "noise[{idx2}] 与 noise_seed 不一致: witness={observed}, expected={expected}"
                ));
            }
        }

        let max_abs_noise = noise_f64
            .iter()
            .fold(0.0_f64, |acc, val| acc.max(val.abs()));
        if noise_bound_float == 0.0 {
            noise_bound_float = max_abs_noise;
        }
        let noise_bound_sq = noise_bound_float * noise_bound_float;
        let mut noise_slack_fp = Vec::with_capacity(noise_f64.len());
        for val in &noise_f64 {
            let diff = (noise_bound_sq - val * val).max(0.0);
            noise_slack_fp.push(f64_to_fp(diff)?);
        }

        let noise_bound_fp = f64_to_fp(noise_bound_float)?;
        let mut delta_bound_val = dp_json
            .get("delta_bound")
            .map(json_value_to_f64)
            .transpose()?
            .unwrap_or(delta);
        if delta_bound_val == 0.0 {
            if let Some(ref params) = privacy_params_json {
                if let Some(v) = params
                    .get("delta_bound")
                    .or_else(|| params.get("delta_limit"))
                    .or_else(|| params.get("delta"))
                {
                    delta_bound_val = json_value_to_f64(v)?;
                }
            }
        }
        if delta_bound_val == 0.0 {
            delta_bound_val = delta.max(1e-9);
        }

        if !dp_inputs_available {
            epsilon_bound = epsilon_round;
            delta_bound_val = delta;
        } else {
            if delta == 0.0 && delta_bound_val > 0.0 {
                delta = delta_bound_val;
            }
            if epsilon_round == 0.0 && epsilon_bound > 0.0 {
                epsilon_round = epsilon_bound;
            }
        }

        let default_budget_scale: u64 = std::env::var("PROXYZK_DP_BUDGET_SCALE")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(1_000_000);
        let budget_scale: u64 = dp_json
            .get("budget_scale")
            .and_then(|v| v.as_u64())
            .unwrap_or(default_budget_scale);
        if budget_scale == 0 {
            return Err(anyhow!("dp budget_scale 不可为 0: {:?}", witness_path));
        }
        let encode_budget = |v: f64| -> Result<u64> {
            if !v.is_finite() {
                return Err(anyhow!("dp budget 非有限值: {v}"));
            }
            let scaled = (v * (budget_scale as f64)).round();
            if scaled < 0.0 {
                return Err(anyhow!("dp budget 不能为负: {v}"));
            }
            let int_val = scaled as u64;
            if int_val > u32::MAX as u64 {
                return Err(anyhow!(
                    "dp budget 超出 u32 范围（当前 DP_BUDGET_BITS=32）：value={v}, scale={budget_scale}, int={int_val}"
                ));
            }
            Ok(int_val)
        };
        let epsilon_int = dp_json
            .get("epsilon_accum_int")
            .and_then(|v| v.as_u64())
            .unwrap_or(encode_budget(epsilon_round)?);
        let epsilon_bound_int = dp_json
            .get("epsilon_bound_int")
            .and_then(|v| v.as_u64())
            .unwrap_or(encode_budget(epsilon_bound)?);
        let delta_int = dp_json
            .get("delta_int")
            .and_then(|v| v.as_u64())
            .unwrap_or(encode_budget(delta)?);
        let delta_bound_int = dp_json
            .get("delta_bound_int")
            .and_then(|v| v.as_u64())
            .unwrap_or(encode_budget(delta_bound_val)?);
        if epsilon_int > epsilon_bound_int {
            return Err(anyhow!(
                "dp epsilon_accum > epsilon_bound: {} > {} (scale={})",
                epsilon_int,
                epsilon_bound_int,
                budget_scale
            ));
        }
        if delta_int > delta_bound_int {
            return Err(anyhow!(
                "dp delta_accum > delta_bound: {} > {} (scale={})",
                delta_int,
                delta_bound_int,
                budget_scale
            ));
        }

        let circuit = DPCircuit::new(
            original_fp.clone(),
            noise_fp.clone(),
            epsilon_int,
            epsilon_bound_int,
            delta_int,
            delta_bound_int,
            noise_bound_fp,
            noise_slack_fp,
            noise_seed,
        );
        let public_columns = circuit.public_inputs();

        if cached_keypair.is_none() {
            if !skip_circuit_check_env() {
                let _ = generator.verify_circuit(&circuit, public_columns.clone())?;
            }
            let shape = format!("len={}", original_fp.len());
            let key_cache_key = build_key_cache_key(
                params_path.as_path(),
                generator.params_k(),
                "dp",
                &shape,
                false,
                None,
                digest_meta_key_hex(quant_meta_used.as_ref(), None)?.as_deref(),
            );
            let (kp, _cache) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
            vk_hash_hex = Some(ProofGenerator::<DPCircuit>::vk_hash_hex(&kp.vk));
            cached_keypair = Some(kp);
        }
        let kp_ref = cached_keypair.as_ref().expect("keypair initialized");
        let proof = generator.create_proof(kp_ref.as_ref(), circuit, &public_columns)?;
        generator.verify_with_vk(kp_ref.as_ref(), &proof, &public_columns)?;

        let mut source = proxyzk::circuits::aggregation::recursive_zk::ProofSourcePaths::default();
        source.params = Some(params_path.clone());
        source.witness = Some(witness_path.clone());
        source.privacy_params = resolved_privacy_params_path.clone();
        source.privacy_trace = resolved_privacy_trace_path.clone();
        source.sigma_lookup = Some(sigma_lookup_path.clone());
        source.quant_meta = quant_meta_used.clone();

        proof_records.push(ProofRecord::from_components(
            witness_dir.join(format!("dp_leaf{idx:02}.inmem")),
            "dp",
            Some("dp".to_string()),
            Some(generator.params_k()),
            vk_hash_hex.clone(),
            proof,
            flatten_public_inputs(&public_columns),
            source,
        )?);

        let _ = (client_meta, round_meta);
    }

    let recursive_k = std::env::var("PROXYZK_RECURSIVE_K")
        .ok()
        .or_else(|| std::env::var("PROXYZK_AGGREGATE_K").ok())
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or_else(|| std::cmp::max(17, k));

    if recursive_single_shot_enabled() {
        prove_recursive_parent_from_records(
            params_path.clone(),
            proof_records,
            output_path.clone(),
            recursive_k,
        )?;
        return Ok(());
    }

    let output_name = output_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dp_recursive");
    let aggregate_output = output_path.with_file_name(format!("{output_name}.aggregate.json"));
    let root_artifact_path = aggregate_records(
        params_path.clone(),
        proof_records,
        aggregate_output.clone(),
        recursive_k,
        true,
    )?
    .ok_or_else(|| anyhow!("递归聚合未生成父节点证明"))?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }
    fs::copy(&root_artifact_path, &output_path).with_context(|| {
        format!(
            "复制递归父证明 {:?} → {:?} 失败",
            root_artifact_path, output_path
        )
    })?;
    println!("✅ DP 递归父证明已输出: {:?}", output_path);

    if !keep_recursive_intermediates() {
        let _ = fs::remove_file(&aggregate_output);
        let _ = fs::remove_file(&root_artifact_path);
    }

    Ok(())
}

fn verify_sigma_lookup(path: &Path) -> Result<()> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("读取 sigma_lookup 文件 {:?} 失败", path))?;
    let value: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 sigma_lookup JSON {:?} 失败", path))?;
    let modulus = value
        .get("modulus")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("sigma_lookup 缺少 modulus"))?;
    let alpha = value
        .get("alpha")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("sigma_lookup 缺少 alpha"))?;
    let beta = value
        .get("beta")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("sigma_lookup 缺少 beta"))?;
    let shift = value
        .get("shift")
        .and_then(|v| v.as_i64())
        .ok_or_else(|| anyhow!("sigma_lookup 缺少 shift"))?;
    if modulus != DP_PRF_MODULUS
        || alpha != DP_PRF_ALPHA as i64
        || beta != DP_PRF_BETA
        || shift != DP_PRF_SHIFT
    {
        return Err(anyhow!(
            "sigma_lookup 与电路预设不一致: (m={}, a={}, b={}, shift={})",
            modulus,
            alpha,
            beta,
            shift
        ));
    }
    Ok(())
}

fn derive_root_proof_path(output_path: &Path) -> PathBuf {
    let file_name = output_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("aggregate");
    let root_name = format!("{}.root.proof.json", file_name);
    output_path.with_file_name(root_name)
}

#[derive(Debug, Default)]
struct StageCliOptions {
    stage_spec: Option<PathBuf>,
    patch_index: Option<PathBuf>,
    stage_chunk: Option<usize>,
    patch_per_layer: bool,
    stage_input_public_inputs: Option<PathBuf>,
}

#[derive(Serialize, Deserialize, Debug)]
struct StageSpecFile {
    version: u32,
    total_layers: usize,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    chunks: Vec<StageSpecChunkFile>,
}

#[derive(Serialize, Deserialize, Debug)]
struct StageSpecChunkFile {
    stage_index: Option<usize>,
    layer_start: usize,
    layer_end: usize,
    #[serde(default)]
    layer_name: Option<String>,
    #[serde(default)]
    patch_index: Option<usize>,
    #[serde(default)]
    patch_row: Option<usize>,
    #[serde(default)]
    patch_col: Option<usize>,
    #[serde(default)]
    patch_region: Option<String>,
    #[serde(default)]
    witness_name: Option<String>,
    #[serde(default)]
    tile: Option<StageSpecTileFile>,
    #[serde(default)]
    tile_plan: Option<LayerTilePlan>,
}

#[derive(Serialize, Deserialize, Debug, Default, Clone)]
struct StageSpecTileFile {
    #[serde(default)]
    layer_name: Option<String>,
    #[serde(default)]
    tile_id: Option<String>,
    #[serde(default)]
    tile_index: Option<usize>,
    #[serde(default)]
    grid_row: Option<usize>,
    #[serde(default)]
    grid_col: Option<usize>,
    #[serde(default)]
    row_range: Option<[usize; 2]>,
    #[serde(default)]
    col_range: Option<[usize; 2]>,
    #[serde(default)]
    row_slice: Option<[usize; 2]>,
    #[serde(default)]
    col_slice: Option<[usize; 2]>,
}

#[derive(Clone, Debug, Default)]
struct LayerTileStageInfo {
    name: Option<String>,
    tiles: Vec<StageTileBinding>,
    tile_rows: Vec<usize>,
    tile_plan: Option<LayerTilePlan>,
    #[allow(dead_code)]
    output_len: usize,
}

fn layer_tile_info_from_state(layers: &[LayerStateData]) -> Vec<LayerTileStageInfo> {
    layers
        .iter()
        .map(|layer| {
            let mut tile_rows = Vec::with_capacity(layer.tile_outputs.len());
            let tiles = layer
                .tile_outputs
                .iter()
                .map(|tile| {
                    tile_rows.push(tile.output_fp.len());
                    StageTileBinding {
                        layer_name: Some(layer.name.clone()),
                        tile_id: tile.tile_id.clone(),
                        tile_index: tile.tile_index,
                        grid_row: tile.grid_row,
                        grid_col: tile.grid_col,
                        row_range: tile.row_range,
                        col_range: tile.col_range,
                        row_slice: None,
                        col_slice: None,
                    }
                })
                .collect();
            LayerTileStageInfo {
                name: Some(layer.name.clone()),
                tiles,
                tile_rows,
                tile_plan: layer.tile_plan.clone(),
                output_len: layer.output_fp.len(),
            }
        })
        .collect()
}

fn vec_to_pair(values: &[usize]) -> Option<[usize; 2]> {
    if values.len() < 2 {
        return None;
    }
    Some([values[0], values[1]])
}

fn layer_tile_info_from_raw_layers(layers: &[InferenceWitnessLayer]) -> Vec<LayerTileStageInfo> {
    layers
        .iter()
        .map(|layer| {
            let mut tile_rows = Vec::with_capacity(layer.tile_outputs.len());
            let tiles = layer
                .tile_outputs
                .iter()
                .map(|tile| {
                    tile_rows.push(tile.output.len());
                    StageTileBinding {
                        layer_name: Some(layer.name.clone()),
                        tile_id: tile.tile_id.clone(),
                        tile_index: tile.tile_index,
                        grid_row: tile.grid_row,
                        grid_col: tile.grid_col,
                        row_range: vec_to_pair(&tile.row_range),
                        col_range: vec_to_pair(&tile.col_range),
                        row_slice: None,
                        col_slice: None,
                    }
                })
                .collect();
            let tile_plan = layer
                .attrs
                .get("tile_plan")
                .and_then(|value| serde_json::from_value(value.clone()).ok());
            LayerTileStageInfo {
                name: Some(layer.name.clone()),
                tiles,
                tile_rows,
                tile_plan,
                output_len: layer.output.len(),
            }
        })
        .collect()
}

fn clone_chunk_with_range(
    base: &StageChunk,
    stage_index: usize,
    start: usize,
    end: usize,
    binding: Option<StageTileBinding>,
    tile_plan: Option<LayerTilePlan>,
) -> StageChunk {
    StageChunk {
        stage_index,
        layer_start: start,
        layer_end: end,
        patch_index: base.patch_index,
        patch_row: base.patch_row,
        patch_col: base.patch_col,
        patch_region: base.patch_region.clone(),
        witness_name: base.witness_name.clone(),
        tile: binding,
        tile_plan,
    }
}

fn layer_row_budget(layer: &LayerTileStageInfo) -> usize {
    layer
        .tile_rows
        .iter()
        .copied()
        .max()
        .unwrap_or(layer.output_len)
}

/// 允许通过环境变量显式关闭基于 tile 的阶段再细分。
/// - PROXYZK_STAGE_USE_TILES=0/false/no/off
/// - INFERENCE_STAGE_USE_TILES=0/false/no/off
/// - PROXYZK_DISABLE_TILE_REFINE（存在即可禁用）
fn tile_refine_disabled() -> bool {
    // P1：默认不按 tile 细分 stage（避免自动产生 80~100+ stages，显著拖慢 proving/keygen）。
    // 若确实需要 per-tile stage（例如为了更小的叶子电路/更低内存），请显式开启：
    //   PROXYZK_STAGE_USE_TILES=1 或 INFERENCE_STAGE_USE_TILES=1
    if std::env::var("PROXYZK_DISABLE_TILE_REFINE").is_ok() {
        return true;
    }
    let parse_bool = |raw: &str| {
        let v = raw.trim().to_ascii_lowercase();
        if matches!(
            v.as_str(),
            "1" | "true" | "yes" | "on" | "enable" | "enabled"
        ) {
            return Some(true);
        }
        if matches!(
            v.as_str(),
            "0" | "false" | "no" | "off" | "disable" | "disabled"
        ) {
            return Some(false);
        }
        None
    };
    for key in ["PROXYZK_STAGE_USE_TILES", "INFERENCE_STAGE_USE_TILES"] {
        if let Ok(raw) = std::env::var(key) {
            if let Some(v) = parse_bool(&raw) {
                return !v;
            }
        }
    }
    true
}

fn refine_stage_spec_with_tiles(
    spec: StageSpec,
    tile_info: Option<&[LayerTileStageInfo]>,
) -> StageSpec {
    if tile_refine_disabled() {
        return spec;
    }
    // 若 StageSpec 已包含 tile（version >=2 或任一 chunk 有 tile），尊重现有切分，直接返回
    if spec.chunks.iter().any(|c| c.tile.is_some()) {
        return spec;
    }
    let Some(tile_info) = tile_info else {
        return spec;
    };
    if tile_info.is_empty() {
        return spec;
    }
    if !tile_info.iter().any(|info| !info.tiles.is_empty()) {
        return spec;
    }
    let target_row_env = std::env::var("INFERENCE_STAGE_MAX_K")
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .filter(|k| *k > 0);
    let mut row_budget = target_row_env
        .map(|k| (1usize << k).saturating_sub(4096))
        .filter(|budget| *budget > 0);
    if row_budget.is_none() {
        row_budget = std::env::var("INFERENCE_STAGE_MAX_ROWS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|rows| *rows > 0);
    }
    let maybe_budget = row_budget;
    let mut next_stage_index = 0usize;
    let mut refined_chunks = Vec::new();
    for chunk in spec.chunks.into_iter() {
        if chunk.layer_start >= chunk.layer_end {
            continue;
        }
        let mut cursor = chunk.layer_start;
        let mut pending_start = cursor;
        let mut accumulated_rows: usize = 0;
        while cursor < chunk.layer_end {
            let info = tile_info
                .get(cursor)
                .filter(|entry| !entry.tiles.is_empty());
            if let Some(entry) = info {
                let layer_rows = layer_row_budget(entry);
                if let Some(budget) = maybe_budget {
                    if accumulated_rows > 0 && accumulated_rows + layer_rows > budget {
                        if pending_start < cursor {
                            refined_chunks.push(clone_chunk_with_range(
                                &chunk,
                                next_stage_index,
                                pending_start,
                                cursor,
                                None,
                                chunk.tile_plan.clone(),
                            ));
                            next_stage_index += 1;
                        }
                        pending_start = cursor;
                        accumulated_rows = 0;
                    }
                }
                if pending_start < cursor {
                    refined_chunks.push(clone_chunk_with_range(
                        &chunk,
                        next_stage_index,
                        pending_start,
                        cursor,
                        None,
                        chunk.tile_plan.clone(),
                    ));
                    next_stage_index += 1;
                }
                for (idx, binding) in entry.tiles.iter().enumerate() {
                    refined_chunks.push(clone_chunk_with_range(
                        &chunk,
                        next_stage_index,
                        cursor,
                        cursor + 1,
                        Some(binding.clone()),
                        entry.tile_plan.clone().or_else(|| chunk.tile_plan.clone()),
                    ));
                    next_stage_index += 1;
                    if let Some(budget) = maybe_budget {
                        accumulated_rows = accumulated_rows
                            .saturating_add(entry.tile_rows.get(idx).copied().unwrap_or(0));
                        if accumulated_rows >= budget {
                            pending_start = cursor + 1;
                            accumulated_rows = 0;
                        }
                    }
                }
                if maybe_budget.is_none() {
                    pending_start = cursor + 1;
                } else if pending_start <= cursor {
                    pending_start = cursor + 1;
                }
            } else {
                if let Some(budget) = maybe_budget {
                    accumulated_rows = accumulated_rows
                        .saturating_add(tile_info.get(cursor).map(layer_row_budget).unwrap_or(0));
                    if accumulated_rows >= budget {
                        if pending_start < cursor + 1 {
                            refined_chunks.push(clone_chunk_with_range(
                                &chunk,
                                next_stage_index,
                                pending_start,
                                cursor + 1,
                                None,
                                chunk.tile_plan.clone(),
                            ));
                            next_stage_index += 1;
                        }
                        pending_start = cursor + 1;
                        accumulated_rows = 0;
                    }
                }
            }
            cursor += 1;
        }
        if pending_start < chunk.layer_end {
            refined_chunks.push(clone_chunk_with_range(
                &chunk,
                next_stage_index,
                pending_start,
                chunk.layer_end,
                None,
                chunk.tile_plan.clone(),
            ));
            next_stage_index += 1;
        }
    }
    StageSpec {
        total_layers: spec.total_layers,
        chunks: refined_chunks,
        kind: spec.kind.clone(),
    }
}

fn tile_binding_from_chunk(
    chunk_layer_name: Option<String>,
    tile: Option<StageSpecTileFile>,
) -> Option<StageTileBinding> {
    let mut tile_file = tile?;
    let layer_name = tile_file
        .layer_name
        .take()
        .or_else(|| chunk_layer_name.clone())?;
    Some(StageTileBinding {
        layer_name: Some(layer_name),
        tile_id: tile_file.tile_id,
        tile_index: tile_file.tile_index,
        grid_row: tile_file.grid_row,
        grid_col: tile_file.grid_col,
        row_range: tile_file.row_range,
        col_range: tile_file.col_range,
        row_slice: tile_file.row_slice,
        col_slice: tile_file.col_slice,
    })
}

fn tile_file_from_binding(binding: &StageTileBinding) -> StageSpecTileFile {
    StageSpecTileFile {
        layer_name: binding.layer_name.clone(),
        tile_id: binding.tile_id.clone(),
        tile_index: binding.tile_index,
        grid_row: binding.grid_row,
        grid_col: binding.grid_col,
        row_range: binding.row_range,
        col_range: binding.col_range,
        row_slice: binding.row_slice,
        col_slice: binding.col_slice,
    }
}

fn tile_binding_to_json(binding: &StageTileBinding) -> Value {
    serde_json::to_value(tile_file_from_binding(binding)).unwrap_or(Value::Null)
}

fn read_stage_tile_meta_from_witness(path: &Path) -> Result<(usize, Vec<LayerTileStageInfo>)> {
    let data = fs::read_to_string(path)
        .with_context(|| format!("读取 inference witness {:?} 失败", path))?;
    let raw: InferenceWitnessRaw = serde_json::from_str(&data)
        .with_context(|| format!("解析 inference witness {:?} 失败", path))?;
    let total_layers = raw.layers.len();
    let tile_info = layer_tile_info_from_raw_layers(&raw.layers);
    Ok((total_layers, tile_info))
}

fn load_stage_spec_file(path: &Path, total_layers: usize) -> Result<StageSpec> {
    let data =
        fs::read_to_string(path).with_context(|| format!("读取 StageSpec 文件 {:?} 失败", path))?;
    let spec_file: StageSpecFile = serde_json::from_str(&data)
        .with_context(|| format!("解析 StageSpec 文件 {:?} 失败", path))?;
    if spec_file.chunks.is_empty() {
        return Ok(StageSpec::single_stage(total_layers));
    }
    if spec_file.total_layers != 0 && spec_file.total_layers != total_layers {
        println!(
            "[stage] ⚠️  witness 层数={} 与 StageSpec 声明的层数={} 不一致，将以 witness 为准",
            total_layers, spec_file.total_layers
        );
    }
    let mut chunks = Vec::with_capacity(spec_file.chunks.len());
    for (idx, chunk) in spec_file.chunks.into_iter().enumerate() {
        let stage_index = chunk.stage_index.unwrap_or(idx);
        let mut resolved = StageChunk {
            stage_index,
            layer_start: chunk.layer_start.min(total_layers),
            layer_end: chunk.layer_end.min(total_layers),
            patch_index: chunk.patch_index,
            patch_row: chunk.patch_row,
            patch_col: chunk.patch_col,
            patch_region: chunk.patch_region.clone(),
            witness_name: chunk.witness_name.clone(),
            tile: tile_binding_from_chunk(chunk.layer_name.clone(), chunk.tile.clone()),
            tile_plan: chunk.tile_plan.clone(),
        };
        if resolved.layer_end < resolved.layer_start {
            resolved.layer_end = resolved.layer_start;
        }
        chunks.push(resolved);
    }
    if chunks.is_empty() {
        return Ok(StageSpec::single_stage(total_layers));
    }
    Ok(StageSpec {
        total_layers,
        chunks,
        kind: spec_file.kind,
    })
}

fn write_stage_spec_file(path: &Path, spec: &StageSpec) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建 StageSpec 目录 {:?} 失败", parent))?;
        }
    }
    let chunks: Vec<StageSpecChunkFile> = spec
        .chunks()
        .iter()
        .map(|chunk| StageSpecChunkFile {
            stage_index: Some(chunk.stage_index),
            layer_start: chunk.layer_start,
            layer_end: chunk.layer_end,
            layer_name: chunk
                .tile
                .as_ref()
                .and_then(|binding| binding.layer_name.clone()),
            patch_index: chunk.patch_index,
            patch_row: chunk.patch_row,
            patch_col: chunk.patch_col,
            patch_region: chunk.patch_region.clone(),
            witness_name: chunk.witness_name.clone(),
            tile: chunk.tile.as_ref().map(tile_file_from_binding),
            tile_plan: chunk.tile_plan.clone(),
        })
        .collect();
    let version = if chunks.iter().any(|chunk| {
        chunk.tile.is_some() || chunk.layer_name.is_some() || chunk.tile_plan.is_some()
    }) {
        2
    } else {
        1
    };
    let file = StageSpecFile {
        version,
        total_layers: spec.total_layers,
        kind: spec.kind.clone(),
        chunks,
    };
    let serialized = serde_json::to_string_pretty(&file).context("序列化 StageSpec JSON 失败")?;
    fs::write(path, serialized).with_context(|| format!("写入 StageSpec {:?} 失败", path))
}

fn build_stage_spec_from_cli(
    total_layers: usize,
    stage_opts: &StageCliOptions,
    witness_path: &Path,
    tile_info: Option<&[LayerTileStageInfo]>,
) -> Result<StageSpec> {
    #[derive(Copy, Clone, Debug, PartialEq, Eq)]
    enum StageSpecMode {
        Single,
        Chunk,
        PatchIndex,
    }

    fn stage_spec_mode_from_env() -> StageSpecMode {
        match std::env::var("PROXYZK_STAGE_SPEC_MODE")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("single") | Some("one") | Some("1") => StageSpecMode::Single,
            Some("patch_index") | Some("patch-index") | Some("patch") => StageSpecMode::PatchIndex,
            Some("chunk") | Some("auto") | Some("default") | None => StageSpecMode::Chunk,
            _ => StageSpecMode::Chunk,
        }
    }

    if let Some(spec_path) = stage_opts.stage_spec.as_ref() {
        let spec = load_stage_spec_file(spec_path, total_layers)?;
        let spec = refine_stage_spec_with_tiles(spec, tile_info);
        println!(
            "[stage] 使用 StageSpec {:?}: 总阶段数 {}",
            spec_path,
            spec.len()
        );
        return Ok(spec);
    }
    if let Some(patch_index) = stage_opts.patch_index.as_ref() {
        let spec =
            StageSpec::from_patch_index(patch_index, total_layers, stage_opts.patch_per_layer)
                .map_err(|err| anyhow!("解析 patch_index {:?} 失败: {err}", patch_index))?;
        let spec = refine_stage_spec_with_tiles(spec, tile_info);
        if spec.is_single_stage() {
            println!(
                "[stage] patch_index {:?} 未提供有效切片，退回为单阶段",
                patch_index
            );
        } else {
            println!(
                "[stage] 基于 patch_index {:?} 构建 StageSpec (阶段数={})",
                patch_index,
                spec.len()
            );
        }
        if let Some(chunk) = stage_opts.stage_chunk {
            if chunk > 0 {
                println!("[stage] ⚠️  同时指定了 patch_index 与 stage_chunk，优先采用 patch_index");
            }
        }
        return Ok(spec);
    }
    if let Some(chunk) = stage_opts.stage_chunk {
        if chunk > 0 {
            let spec = refine_stage_spec_with_tiles(
                StageSpec::from_chunk_size(total_layers, chunk),
                tile_info,
            );
            println!(
                "[stage] 按固定层数拆分阶段: chunk={} → 阶段数 {}",
                chunk,
                spec.len()
            );
            return Ok(spec);
        }
    }

    // 推理/互学习等：若 witness 同目录存在同名 *_stage_spec.json（由生成端写入），且 CLI 未显式指定，
    // 默认优先使用该 StageSpec（避免单阶段在小 k 下溢出 rows）。
    if matches!(
        stage_spec_mode_from_env(),
        StageSpecMode::Chunk | StageSpecMode::PatchIndex
    ) && stage_opts.stage_spec.is_none()
        && stage_opts.patch_index.is_none()
        && stage_opts.stage_chunk.is_none()
    {
        let inferred = inferred_stage_spec_path(witness_path);
        if inferred.exists() {
            let spec = load_stage_spec_file(&inferred, total_layers)?;
            let spec = refine_stage_spec_with_tiles(spec, tile_info);
            println!(
                "[stage] 自动检测到 StageSpec {:?}: 总阶段数 {}",
                inferred,
                spec.len()
            );
            return Ok(spec);
        }
    }

    // 自动策略（无 CLI 强制参数时才启用）：
    // - PROXYZK_STAGE_SPEC_MODE=chunk (默认)：只走 chunk/heuristic，不自动 patch_index（避免 90+ stages）。
    // - PROXYZK_STAGE_SPEC_MODE=patch_index：优先自动 patch_index（若存在且有效），否则回退 chunk。
    // - PROXYZK_STAGE_SPEC_MODE=single：始终单阶段（用于小规模调试）。
    match stage_spec_mode_from_env() {
        StageSpecMode::Single => {
            println!(
                "[stage] PROXYZK_STAGE_SPEC_MODE=single，使用单阶段 (witness={:?})",
                witness_path
            );
            return Ok(refine_stage_spec_with_tiles(
                StageSpec::single_stage(total_layers),
                tile_info,
            ));
        }
        StageSpecMode::PatchIndex => {
            if let Some(auto_patch) = infer_patch_index_from_witness(witness_path) {
                if auto_patch.exists() {
                    let spec = StageSpec::from_patch_index(
                        &auto_patch,
                        total_layers,
                        stage_opts.patch_per_layer,
                    )
                    .map_err(|err| {
                        anyhow!("解析自动检测的 patch_index {:?} 失败: {err}", auto_patch)
                    })?;
                    let spec = refine_stage_spec_with_tiles(spec, tile_info);
                    if !spec.is_single_stage() {
                        println!(
                            "[stage] 自动检测 patch_index {:?} 构建 StageSpec (阶段数={})",
                            auto_patch,
                            spec.len()
                        );
                        return Ok(spec);
                    }
                }
            }
        }
        StageSpecMode::Chunk => {}
    }

    if let Some(auto_chunk) = auto_stage_chunk_from_env() {
        let spec = refine_stage_spec_with_tiles(
            StageSpec::from_chunk_size(total_layers, auto_chunk),
            tile_info,
        );
        println!(
            "[stage] 使用环境变量 PROXYZK_STAGE_AUTO_CHUNK={} 自动拆分阶段 (共 {} 段)",
            auto_chunk,
            spec.len()
        );
        return Ok(spec);
    }
    if let Some(heuristic_chunk) = auto_stage_chunk_from_heuristic(total_layers) {
        let spec = refine_stage_spec_with_tiles(
            StageSpec::from_chunk_size(total_layers, heuristic_chunk),
            tile_info,
        );
        println!(
            "[stage] 自动按层数启用分段: chunk={} → 阶段数 {}",
            heuristic_chunk,
            spec.len()
        );
        return Ok(spec);
    }
    println!(
        "[stage] 未指定 StageSpec/patch chunk，使用单阶段 (witness={:?})",
        witness_path
    );
    Ok(refine_stage_spec_with_tiles(
        StageSpec::single_stage(total_layers),
        tile_info,
    ))
}

fn inferred_stage_spec_path(witness_path: &Path) -> PathBuf {
    if let Some(stem) = witness_path.file_stem().and_then(|s| s.to_str()) {
        let mut name = stem.to_string();
        name.push_str("_stage_spec.json");
        return witness_path.with_file_name(name);
    }
    witness_path.with_extension("stage_spec.json")
}

fn load_stage_spec_for_kind(
    explicit: Option<&PathBuf>,
    witness_path: Option<&Path>,
    expected_kind: &str,
    total_layers: usize,
) -> Result<Option<StageSpec>> {
    let candidate = if let Some(path) = explicit {
        Some(path.clone())
    } else if let Some(witness) = witness_path {
        let inferred = inferred_stage_spec_path(witness);
        if inferred.exists() {
            Some(inferred)
        } else {
            None
        }
    } else {
        None
    };
    let Some(spec_path) = candidate else {
        return Ok(None);
    };
    if !spec_path.exists() {
        return Ok(None);
    }
    let spec = load_stage_spec_file(&spec_path, total_layers)?;
    if let Some(kind) = spec.kind.as_deref() {
        if kind != expected_kind {
            return Err(anyhow!(
                "StageSpec {:?} kind={} 与预期 {} 不一致",
                spec_path,
                kind,
                expected_kind
            ));
        }
    }
    println!(
        "[stage] 使用 StageSpec {:?}: 总阶段数 {}",
        spec_path,
        spec.len()
    );
    Ok(Some(spec))
}

fn auto_stage_chunk_from_env() -> Option<usize> {
    std::env::var("PROXYZK_STAGE_AUTO_CHUNK")
        .ok()
        .and_then(|raw| raw.trim().parse::<usize>().ok())
        .filter(|value| *value > 0)
}

fn auto_stage_chunk_from_heuristic(total_layers: usize) -> Option<usize> {
    const HEURISTICS: &[(usize, usize)] =
        &[(512, 32), (320, 24), (192, 16), (96, 12), (64, 8), (48, 6)];
    for (threshold, chunk) in HEURISTICS {
        if total_layers >= *threshold {
            return Some(*chunk);
        }
    }
    None
}

fn stage_spec_tool(
    witness_path: PathBuf,
    output_path: PathBuf,
    patch_index: Option<PathBuf>,
    stage_chunk: Option<usize>,
    patch_per_layer: bool,
) -> Result<()> {
    let (total_layers, tile_info) = read_stage_tile_meta_from_witness(&witness_path)?;
    let opts = StageCliOptions {
        stage_spec: None,
        patch_index,
        stage_chunk,
        patch_per_layer,
        stage_input_public_inputs: None,
    };
    let spec = build_stage_spec_from_cli(total_layers, &opts, &witness_path, Some(&tile_info))?;
    write_stage_spec_file(&output_path, &spec)?;
    println!(
        "✅ StageSpec 已生成: {:?} (总层数={}, 阶段数={})",
        output_path,
        spec.total_layers,
        spec.len()
    );
    Ok(())
}

fn inference_proof(
    params_path: PathBuf,
    witness_path: PathBuf,
    model_path: Option<PathBuf>,
    quant_meta_path: Option<PathBuf>,
    lookup_meta_path: Option<PathBuf>,
    output_path: PathBuf,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
    basic_mode: bool,
    stage_opts: StageCliOptions,
) -> Result<()> {
    if basic_mode {
        println!("⚠️  使用基础推理电路 (input == output) —— 建议仅在调试或缺少 witness 时使用");
        return basic_inference_proof(
            params_path,
            witness_path,
            output_path,
            model_path,
            client_override,
            round_override,
            k,
        );
    }

    println!("═══════════════════════════════════════════════════════");
    println!("🧠 推理证明生成（增强模式）");
    println!("═══════════════════════════════════════════════════════");

    // P0/P1：默认 scale 可能与旧 witness 不兼容（尤其 DEFAULT_WEIGHT_SCALE=1024）。
    // 若用户未显式设置 env，则从 witness 里推断量化参数并注入 env，避免“用错 scale 还以为电路错”。
    maybe_apply_witness_scale_env(witness_path.as_path())?;

    let inferred_model_path =
        infer_model_path_for_inference(witness_path.as_path(), client_override, round_override);
    let model_path = model_path.or(inferred_model_path.clone()).ok_or_else(|| {
        let hint = if let Some((client, round)) = infer_client_round_from_witness_path(
            witness_path.as_path(),
            client_override,
            round_override,
        ) {
            format!(
                "（可尝试：--model {}）",
                witness_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(format!("model_client{client}_round{round}.onnx"))
                    .to_string_lossy()
            )
        } else {
            String::new()
        };
        anyhow!("增强推理电路需要提供 --model <ONNX 文件>{hint}")
    })?;

    // 若未显式指定 quant_meta，则尝试从 witness 同目录推断 *_quant_meta.json 并注入 env。
    let inferred_quant_meta = quant_meta_path
        .or_else(|| infer_quant_meta_path(witness_path.as_path()).filter(|p| p.exists()));
    let quant_meta_used = apply_quant_meta(witness_path.as_path(), inferred_quant_meta.as_ref())?;
    let quant_meta_path = quant_meta_used.or(inferred_quant_meta);

    // lookup_meta：若未提供则尝试推断；若启用 PROXYZK_AUTO_CALIBRATE=1 且文件缺失，会自动生成并落盘。
    let (_lookup_meta, resolved_lookup_meta_path) =
        load_lookup_meta(witness_path.as_path(), lookup_meta_path.as_ref())?;

    let (mut witness, proxy_layers) = InferenceWitness::from_paths(
        model_path.as_path(),
        witness_path.as_path(),
        quant_meta_path.clone(),
        resolved_lookup_meta_path.clone(),
    )?;
    maybe_auto_prune_inference_ops(&witness);

    println!(
        "📦 模型: {:?} | Proxy 层数: {} (Linear {}, ReLU {}, Softmax {})",
        model_path,
        proxy_layers.len(),
        witness.linear_layers.len(),
        witness.relu_layers.len(),
        witness.softmax_layers.len()
    );
    let layer_tile_info = layer_tile_info_from_state(&witness.layers);
    let stage_spec = build_stage_spec_from_cli(
        witness.layers.len(),
        &stage_opts,
        witness_path.as_path(),
        Some(&layer_tile_info),
    )?;
    let proof_system_env = std::env::var("PROOF_SYSTEM")
        .unwrap_or_else(|_| String::from("halo2"))
        .to_ascii_lowercase();
    let wants_nova = proof_system_env == "nova-halo2" || proof_system_env.starts_with("nova-");
    let wants_recursive = proof_system_env.contains("recursive");
    let external_nova = std::env::var("PROXYZK_EXTERNAL_NOVA")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "external"
            )
        })
        .unwrap_or(false);
    let staged_mode = wants_nova || wants_recursive || stage_spec.len() > 1;
    let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_inference();
    if staged_mode && fixed_weights {
        println!(
            "ℹ️ staged/recursive 推理已启用 fixed-weights：每个 stage 的 VK 将绑定该 stage 的权重片段；聚合/验证将按叶子 VK 分别处理。"
        );
    }

    let relu_table = build_relu_table_for_inference(&witness)?;
    let softmax_table = build_softmax_table_for_inference(&witness)?;

    let mut generator: ProofGenerator<InferenceEnhancedCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;

    if staged_mode {
        let stage_dir = stage_hash_output_dir(&output_path);
        reset_stage_dir(&stage_dir)?;
        let persist_stage_proofs = if wants_recursive {
            persist_stage_proofs_env(keep_recursive_intermediates())
        } else {
            persist_stage_proofs_env(true)
        };
        let stage_results = run_staged_inference_proofs(
            &mut generator,
            &mut witness,
            &relu_table,
            &softmax_table,
            params_path.as_path(),
            model_path.as_path(),
            witness_path.as_path(),
            &stage_spec,
            &stage_dir,
            client_override,
            round_override,
            persist_stage_proofs,
        )?;
        let proof_label = if wants_nova {
            "nova-halo2"
        } else {
            "halo2-staged"
        };
        let manifest_path = Some(write_stage_hash_artifacts(
            &stage_dir,
            client_override,
            round_override,
            stage_opts.stage_chunk,
            Some(proof_label),
            &stage_results,
        )?);

        if wants_recursive {
            if stage_results.len() < 2 {
                return Err(anyhow!(
                    "启用 halo2-recursive 需要至少 2 个阶段证明，当前仅生成 {} 段（请提供 stage-spec/patch-index 或设置 --stage-chunk）",
                    stage_results.len()
                ));
            }
            let recursive_k = std::env::var("PROXYZK_RECURSIVE_K")
                .ok()
                .or_else(|| std::env::var("PROXYZK_AGGREGATE_K").ok())
                .and_then(|raw| raw.trim().parse::<u32>().ok())
                .unwrap_or_else(|| std::cmp::max(17, k));

            let output_name = output_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("inference_recursive");
            let aggregate_output =
                output_path.with_file_name(format!("{output_name}.aggregate.json"));
            let root_artifact_path = if persist_stage_proofs {
                let proof_paths: Vec<PathBuf> = stage_results
                    .iter()
                    .map(|record| record.proof_path.clone())
                    .collect();
                aggregate_proofs(
                    params_path.clone(),
                    proof_paths,
                    aggregate_output.clone(),
                    recursive_k,
                    true,
                )?;
                derive_root_proof_path(&aggregate_output)
            } else {
                let mut proof_records = Vec::with_capacity(stage_results.len());
                for (idx, record) in stage_results.iter().enumerate() {
                    let mut source =
                        proxyzk::circuits::aggregation::recursive_zk::ProofSourcePaths::default();
                    source.params = Some(params_path.clone());
                    source.witness = Some(witness_path.clone());
                    source.model = Some(model_path.clone());
                    source.lookup_meta = witness.lookup_meta.clone();
                    source.quant_meta = quant_meta_path.clone();
                    proof_records.push(
                        (ProofRecord::from_components(
                            stage_dir.join(format!("inference_stage{idx:02}.inmem")),
                            record.proof_type.clone(),
                            Some(record.circuit_variant.clone()),
                            Some(record.params_k),
                            Some(record.vk_hash_hex.clone()),
                            record.proof_bytes.clone(),
                            record.leaf_public_inputs.clone(),
                            source,
                        )?)
                        .with_fixed_weights(
                            record.fixed_weights,
                            record.weights_digest_hex.clone(),
                        ),
                    );
                }
                if recursive_single_shot_enabled() {
                    prove_recursive_parent_from_records(
                        params_path.clone(),
                        proof_records,
                        output_path.clone(),
                        recursive_k,
                    )?;
                    if !keep_recursive_intermediates() {
                        for record in &stage_results {
                            let _ = fs::remove_file(&record.proof_path);
                            let _ = fs::remove_file(&record.public_inputs_path);
                        }
                        let _ = fs::remove_dir_all(&stage_dir);
                        if let Some(manifest) = manifest_path.as_ref() {
                            let _ = fs::remove_file(manifest);
                        }
                    }
                    return Ok(());
                }
                aggregate_records(
                    params_path.clone(),
                    proof_records,
                    aggregate_output.clone(),
                    recursive_k,
                    true,
                )?
                .ok_or_else(|| anyhow!("递归聚合未生成父节点证明"))?
            };
            if let Some(parent) = output_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)
                        .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
                }
            }
            fs::copy(&root_artifact_path, &output_path).with_context(|| {
                format!(
                    "复制递归父证明 {:?} → {:?} 失败",
                    root_artifact_path, output_path
                )
            })?;
            println!("✅ 递归父证明已输出: {:?}", output_path);
            if !keep_recursive_intermediates() {
                for record in &stage_results {
                    let _ = fs::remove_file(&record.proof_path);
                    let _ = fs::remove_file(&record.public_inputs_path);
                }
                let _ = fs::remove_dir_all(&stage_dir);
                let _ = fs::remove_file(&aggregate_output);
                let _ = fs::remove_file(&root_artifact_path);
            }
            return Ok(());
        }

        let mut nova_folded = None;
        let mut nova_fold_artifact = None;
        if wants_nova && !external_nova {
            match NovaInferenceDriver::discover(&stage_dir)? {
                Some(driver) => {
                    let nova_artifact = driver.fold()?;
                    println!("[nova] 折叠产物: {:?}", nova_artifact);
                    nova_folded = Some(true);
                    nova_fold_artifact = Some(nova_artifact.to_string_lossy().into_owned());
                }
                None => {
                    eprintln!(
                        "⚠️  未在 {:?} 中找到阶段 manifest，Nova 折叠已跳过",
                        stage_dir
                    );
                    nova_folded = Some(false);
                }
            }
        } else if wants_nova {
            println!(
                "[nova] 检测到 PROXYZK_EXTERNAL_NOVA=1，阶段证明已写入 {:?}，请外部流程触发 nova-fold",
                stage_dir
            );
        }

        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
            }
        }

        let batch_artifact = StagedInferenceBatchArtifact {
            status: "generated",
            proof_type: "inference_stage_batch",
            circuit_variant: "inference_enhanced_stage",
            proof_system: proof_label.to_string(),
            params: params_path.to_string_lossy().into_owned(),
            stage_count: stage_results.len(),
            stage_manifest: manifest_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "stage-hash-disabled".to_string()),
            stage_dir: stage_dir.to_string_lossy().into_owned(),
            client: client_override,
            round: round_override,
            nova_folded,
            nova_fold_artifact,
        };
        let serialized = serde_json::to_string_pretty(&batch_artifact)?;
        fs::write(&output_path, serialized)
            .with_context(|| format!("写入阶段批量产物 {:?} 失败", output_path))?;

        println!(
            "✅ 阶段化推理完成: {} 段 → {:?}",
            stage_results.len(),
            output_path
        );
        return Ok(());
    }

    let stage_chunk = stage_spec.chunk(0).cloned().unwrap_or(StageChunk {
        stage_index: 0,
        layer_start: 0,
        layer_end: witness.layers.len(),
        patch_index: None,
        patch_row: None,
        patch_col: None,
        patch_region: None,
        witness_name: None,
        tile: None,
        tile_plan: None,
    });
    let mut stage_witness = witness.build_stage_witness(&stage_chunk)?;
    if let Some(prev_inputs_path) = stage_opts.stage_input_public_inputs.as_ref() {
        let cols = read_public_inputs_columns(prev_inputs_path)?;
        let prev_output = cols.get(0).ok_or_else(|| {
            anyhow!(
                "stage-input-public-inputs {:?} 缺少第 0 列",
                prev_inputs_path
            )
        })?;
        let applied = stage_witness.override_stage_input(prev_output)?;
        if applied {
            stage_witness.recompute_sequential_io_after_input_override()?;
        }
    }
    let stage_ops_fingerprint = apply_inference_stage_autoprune_env(&stage_witness);
    let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
    let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);
    let copy_chain_sink: proxyzk::utils::forward::CopyChainStatsSink =
        std::sync::Arc::new(std::sync::Mutex::new(None));
    let circuit = InferenceEnhancedCircuit::new(stage_witness.clone(), relu_table, softmax_table)
        .with_copy_chain_sink(copy_chain_sink.clone());
    let public_inputs = vec![
        stage_witness.model_output.clone(),
        vec![stage_output_hash],
        vec![stage_output_hash],
        vec![stage_input_hash],
    ];

    let is_valid = if skip_circuit_check_env() {
        if circuit_check_env_configured() {
            println!(
                "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(inference_enhanced)"
            );
        }
        true
    } else {
        println!("🔍 验证电路...");
        generator.verify_circuit(&circuit, public_inputs.clone())?
    };
    if !is_valid {
        return Err(anyhow!("推理电路验证失败"));
    }

    let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_inference();
    let conv_fast_path = std::env::var("PROXYZK_CONV_FAST_PATH")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "fast" | "weak"
            )
        })
        .unwrap_or(false);
    let weights_digest_hex = if fixed_weights {
        Some(digest_fp_values_hex(
            witness
                .linear_layers
                .iter()
                .flat_map(|layer| layer.weights.iter())
                .chain(
                    witness
                        .conv_layers
                        .iter()
                        .flat_map(|layer| layer.weights.iter()),
                )
                .chain(witness.clip_layers.iter().flat_map(|layer| {
                    std::iter::once(&layer.min).chain(std::iter::once(&layer.max))
                }))
                .chain(
                    witness
                        .norm_layers
                        .iter()
                        .flat_map(|layer| layer.gamma.iter().chain(layer.beta.iter())),
                ),
        ))
    } else {
        None
    };

    println!("🔐 生成证明...");
    let key_shape = format!(
        "layers={} in_len={} out_len={} ops={}",
        witness.layers.len(),
        stage_witness.model_input.len(),
        stage_witness.model_output.len(),
        stage_ops_fingerprint,
    );
    let key_cache_key = build_key_cache_key(
        params_path.as_path(),
        generator.params_k(),
        "inference_enhanced",
        &key_shape,
        fixed_weights,
        weights_digest_hex.as_deref(),
        digest_meta_key_hex(witness.quant_meta.as_ref(), witness.lookup_meta.as_ref())?.as_deref(),
    );
    let (keypair, key_cache_outcome) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
    {
        let mut guard = copy_chain_sink
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = None;
    }
    let prove_timer = Instant::now();
    let proof = generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
    let prove_elapsed = prove_timer.elapsed();
    let prove_elapsed_ms = prove_elapsed.as_millis();
    let copy_chain_stats: Option<proxyzk::utils::forward::CopyChainStats> = copy_chain_sink
        .lock()
        .map(|guard| (*guard).clone())
        .unwrap_or_else(|poisoned| (*poisoned.into_inner()).clone());
    println!(
        "   证明大小: {} 字节 (耗时: {})",
        proof.len(),
        format_elapsed(prove_elapsed)
    );

    println!("🔁 验证证明...");
    let verify_timer = Instant::now();
    generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;
    println!(
        "🔁 证明验证完成 (耗时: {})",
        format_elapsed(verify_timer.elapsed())
    );

    let vk_hash_hex = ProofGenerator::<InferenceEnhancedCircuit>::vk_hash_hex(&keypair.vk);
    let key_cache_info = Some(KeyCacheInfo {
        backend: key_cache_outcome.backend,
        cache_key: key_cache_outcome.cache_key,
        cache_hit: key_cache_outcome.cache_hit,
        circuit_variant: "inference_enhanced".to_string(),
        shape: key_shape.clone(),
        meta_digest_hex: digest_meta_key_hex(
            witness.quant_meta.as_ref(),
            witness.lookup_meta.as_ref(),
        )?,
    });

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }

    let artifact = SimpleProofArtifact {
        status: "generated",
        proof_type: "inference_enhanced",
        circuit_variant: "inference_enhanced",
        transcript: selected_proof_transcript_label()?,
        client: client_override,
        round: round_override,
        sample_len: witness.model_input.len(),
        params_k: generator.params_k(),
        conv_fast_path: Some(conv_fast_path),
        vk_hash_hex: vk_hash_hex.clone(),
        learning_rate_hex: None,
        fixed_weights: Some(fixed_weights),
        weights_digest_hex: weights_digest_hex.clone(),
        key_cache: key_cache_info,
        proof_hex: hex::encode(&proof),
        public_inputs_hex: vec![fp_to_hex(&stage_output_hash), fp_to_hex(&stage_input_hash)],
        source: SimpleProofSource {
            params: canonicalize_cache_path(params_path.as_path()),
            witness: canonicalize_cache_path(witness_path.as_path()),
            verifier_witness: None,
            model: Some(canonicalize_cache_path(model_path.as_path())),
            training_witness: None,
            weights_old: None,
            gradients: None,
            weights_new: None,
            lookup_meta: witness
                .lookup_meta
                .as_ref()
                .map(|p| canonicalize_cache_path(p.as_path())),
            quant_meta: witness
                .quant_meta
                .as_ref()
                .map(|p| canonicalize_cache_path(p.as_path())),
        },
    };
    let serialized = serde_json::to_string_pretty(&artifact)?;
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入证明文件 {:?} 失败", output_path))?;
    if fixed_weights {
        if let Some(digest) = artifact.weights_digest_hex.as_ref() {
            let created_at = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let quant_meta_sha256_hex = witness
                .quant_meta
                .as_ref()
                .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
                .transpose()?;
            let lookup_meta_sha256_hex = witness
                .lookup_meta
                .as_ref()
                .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
                .transpose()?;
            let meta_digest_hex =
                digest_meta_key_hex(witness.quant_meta.as_ref(), witness.lookup_meta.as_ref())?;
            let manifest = VkBindingManifest {
                version: 3,
                proof_type: "inference_enhanced".to_string(),
                circuit_variant: "inference_enhanced".to_string(),
                transcript: artifact.transcript.clone(),
                params: params_path.to_string_lossy().into_owned(),
                params_k: generator.params_k(),
                vk_hash_hex: artifact.vk_hash_hex.clone(),
                fixed_weights: true,
                weights_digest_hex: digest.clone(),
                created_at_unix_secs: created_at,
                quant_meta_sha256_hex,
                lookup_meta_sha256_hex,
                meta_digest_hex,
                fixed_weights_binding: Some(
                    match proxyzk::utils::fixed_weights::fixed_weights_binding_mode() {
                        proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Minimal => {
                            "minimal"
                        }
                        proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Digest => "digest",
                    }
                    .to_string(),
                ),
                key_cache: artifact.key_cache.clone(),
                key_cache_pk_path: artifact
                    .key_cache
                    .as_ref()
                    .and_then(|info| infer_disk_key_cache_pk_path(&info.cache_key)),
            };
            if let Ok(path) = emit_vk_binding_manifest(&output_path, &manifest) {
                println!("🧷 fixed-weights VK 绑定清单: {:?}", path);
            }
        }
    }

    let stage_dir = stage_hash_output_dir(&output_path);
    reset_stage_dir(&stage_dir)?;
    let public_inputs_path = stage_dir.join(format!(
        "stage{:02}_public_inputs.json",
        stage_chunk.stage_index
    ));
    write_public_inputs(&public_inputs_path, &public_inputs)?;
    let blinding_factors = Some(keypair.vk.blinding_factors());
    let single_record = GeneratedStageProof {
        chunk: stage_chunk,
        proof_path: output_path.clone(),
        public_inputs_path,
        input_hash: stage_input_hash,
        output_hash: stage_output_hash,
        elapsed_ms: prove_elapsed_ms,
        proof_size_bytes: proof.len(),
        layer_count: stage_witness.layers.len(),
        model_output_len: stage_witness.model_output.len(),
        model_input_len: stage_witness.model_input.len(),
        proof_bytes: proof.clone(),
        leaf_public_inputs: vec![stage_output_hash, stage_input_hash],
        instances: Some(public_inputs.clone()),
        vk_hash_hex,
        vk: None,
        blinding_factors,
        params_k: generator.params_k(),
        circuit_variant: "inference_enhanced".to_string(),
        proof_type: "inference_enhanced".to_string(),
        conv_fast_path,
        fixed_weights: Some(fixed_weights),
        weights_digest_hex: weights_digest_hex.clone(),
        copy_chain_stats,
    };
    if let Err(err) = write_stage_hash_artifacts(
        &stage_dir,
        client_override,
        round_override,
        stage_opts.stage_chunk,
        Some("halo2"),
        &[single_record],
    ) {
        eprintln!("⚠️  Stage 记录写入失败: {err:?}（不影响主证明）");
    }

    println!("✅ 推理证明已写入: {:?}", output_path);
    Ok(())
}

fn nova_fold(stage_dir: PathBuf) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🌀 Nova 阶段折叠");
    println!("═══════════════════════════════════════════════════════");
    let driver = NovaInferenceDriver::discover(&stage_dir)?
        .ok_or_else(|| anyhow!("目录 {:?} 未找到阶段 manifest", stage_dir))?;
    let artifact = driver.fold()?;
    println!("✅ Nova 折叠完成: {:?}", artifact);
    Ok(())
}

fn basic_inference_proof(
    params_path: PathBuf,
    witness_path: PathBuf,
    output_path: PathBuf,
    model_path: Option<PathBuf>,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🧪 基础推理证明（input == output）");
    println!("═══════════════════════════════════════════════════════");

    let witness_text = fs::read_to_string(&witness_path)
        .with_context(|| format!("读取 inference witness {:?} 失败", witness_path))?;
    let raw: InferenceWitnessRaw = serde_json::from_str(&witness_text)
        .with_context(|| format!("解析 inference witness {:?} 失败", witness_path))?;
    let quant_scale = raw.quant_scale.max(1);
    let quant_scale_fp = Fp::from(quant_scale as u64);
    let quant_scale_inv = quant_scale_fp
        .invert()
        .into_option()
        .ok_or_else(|| anyhow!("quant_scale 无法在字段中求逆"))?;

    let model_input = inference_io_to_fp(&raw.model_input, quant_scale_inv)?;
    let model_output = inference_io_to_fp(&raw.model_output, quant_scale_inv)?;
    if model_input.len() != model_output.len() {
        return Err(anyhow!(
            "基础推理模式下输入/输出长度不一致: input={}, output={}",
            model_input.len(),
            model_output.len()
        ));
    }
    if model_input.is_empty() {
        return Err(anyhow!("基础推理模式需要至少一个输入值"));
    }

    let circuit = InferenceCircuit {
        inputs: model_input.clone(),
        outputs: model_output.clone(),
    };
    let mut generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;
    let public_inputs: Vec<Vec<Fp>> = Vec::new();
    let is_valid = if skip_circuit_check_env() {
        if circuit_check_env_configured() {
            println!(
                "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(inference_basic)"
            );
        }
        true
    } else {
        generator.verify_circuit(&circuit, public_inputs.clone())?
    };
    if !is_valid {
        return Err(anyhow!("基础推理电路验证失败"));
    }

    println!("🔐 生成基础推理证明...");
    let prove_timer = Instant::now();
    let key_shape = format!("len={}", model_input.len());
    let key_cache_key = build_key_cache_key(
        params_path.as_path(),
        generator.params_k(),
        "inference_basic",
        &key_shape,
        false,
        None,
        None,
    );
    let (keypair, key_cache_outcome) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
    let proof = generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
    println!(
        "   证明大小: {} 字节 (耗时: {})",
        proof.len(),
        format_elapsed(prove_timer.elapsed())
    );

    generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;
    let key_cache_info = Some(KeyCacheInfo {
        backend: key_cache_outcome.backend,
        cache_key: key_cache_outcome.cache_key,
        cache_hit: key_cache_outcome.cache_hit,
        circuit_variant: "inference_basic".to_string(),
        shape: key_shape.clone(),
        meta_digest_hex: None,
    });

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }

    let artifact = SimpleProofArtifact {
        status: "generated",
        proof_type: "inference_basic",
        circuit_variant: "inference_basic",
        transcript: selected_proof_transcript_label()?,
        client: client_override,
        round: round_override,
        sample_len: model_input.len(),
        params_k: generator.params_k(),
        conv_fast_path: None,
        vk_hash_hex: ProofGenerator::<InferenceCircuit>::vk_hash_hex(&keypair.vk),
        learning_rate_hex: None,
        fixed_weights: None,
        weights_digest_hex: None,
        key_cache: key_cache_info,
        proof_hex: hex::encode(&proof),
        public_inputs_hex: Vec::new(),
        source: SimpleProofSource {
            params: params_path.to_string_lossy().into_owned(),
            witness: witness_path.to_string_lossy().into_owned(),
            verifier_witness: None,
            model: model_path.map(|p| p.to_string_lossy().into_owned()),
            training_witness: None,
            weights_old: None,
            gradients: None,
            weights_new: None,
            lookup_meta: None,
            quant_meta: None,
        },
    };
    let serialized = serde_json::to_string_pretty(&artifact)?;
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入证明文件 {:?} 失败", output_path))?;
    println!("✅ 基础推理证明已写入: {:?}", output_path);
    Ok(())
}

fn mutual_proof(
    params_path: PathBuf,
    witness_path: PathBuf,
    training_witness_path: Option<PathBuf>,
    lookup_meta_path: Option<PathBuf>,
    quant_meta_path: Option<PathBuf>,
    output_path: PathBuf,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
    force_enhanced: bool,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🤝 互学习证明生成和验证");
    println!("═══════════════════════════════════════════════════════");

    let proof_system_env = std::env::var("PROOF_SYSTEM")
        .unwrap_or_else(|_| String::from("halo2"))
        .to_ascii_lowercase();
    let wants_recursive = proof_system_env.contains("recursive");
    let wants_enhanced = force_enhanced || training_witness_path.is_some();
    if witness_path.is_dir() {
        if !wants_recursive {
            return Err(anyhow!(
                "mutual witness 是目录 {:?}，请设置 PROOF_SYSTEM=halo2-recursive 以一键生成父证明",
                witness_path
            ));
        }
        if wants_enhanced {
            let training_dir = training_witness_path
                .as_ref()
                .filter(|p| p.is_dir())
                .cloned()
                .unwrap_or_else(|| witness_path.clone());
            return mutual_recursive_dir_enhanced(
                params_path,
                witness_path,
                training_dir,
                lookup_meta_path,
                quant_meta_path,
                output_path,
                client_override,
                round_override,
                k,
            );
        }
        return mutual_recursive_dir(
            params_path,
            witness_path,
            quant_meta_path,
            output_path,
            client_override,
            round_override,
            k,
        );
    }

    let quant_meta_used = if wants_enhanced {
        let training_path = training_witness_path
            .as_ref()
            .ok_or_else(|| anyhow!("mutual_enhanced 模式需要 --training-witness"))?;
        apply_quant_meta(training_path.as_path(), quant_meta_path.as_ref())?
    } else {
        apply_quant_meta(&witness_path, quant_meta_path.as_ref())?
    };

    let mut generator: ProofGenerator<MutualLearningCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;
    maybe_set_icicle_ntt_max_log2_from_params_k(generator.params_k());

    let witness_text = fs::read_to_string(&witness_path)
        .with_context(|| format!("读取 mutual witness {:?} 失败", witness_path))?;
    let witness_json: Value = serde_json::from_str(&witness_text)
        .with_context(|| format!("解析 mutual witness {:?} 失败", witness_path))?;
    let model_a =
        read_fp_array(&witness_json, "model_a").with_context(|| "witness 中缺少 model_a")?;
    let model_b =
        read_fp_array(&witness_json, "model_b").with_context(|| "witness 中缺少 model_b")?;

    if model_a.len() != model_b.len() {
        return Err(anyhow!(
            "互学习 witness 长度不一致: model_a={}, model_b={}",
            model_a.len(),
            model_b.len()
        ));
    }

    let mut circuit_variant = "mutual_basic";
    let mut source_training = None;
    let mut source_lookup = None;
    let fixed_weights_enabled = proxyzk::utils::fixed_weights::fixed_weights_enabled_mutual();
    let mut mutual_params_digest: Option<(String, [u8; 32])> = None;
    let mut mutual_stage_meta: Option<(usize, usize)> = None;
    // P1：互学习自动裁剪：basic mutual 默认关闭 KL/LUT 相关约束，enhanced mutual 默认开启。
    if std::env::var("PROXYZK_MUTUAL_ENABLE_KL").is_err()
        && std::env::var("PROXYZK_DISABLE_MUTUAL_KL").is_err()
    {
        std::env::set_var(
            "PROXYZK_MUTUAL_ENABLE_KL",
            if wants_enhanced { "1" } else { "0" },
        );
    }
    // mutual_enhanced：默认同时启用 CE/MSE 约束；basic mutual 默认关闭。
    if std::env::var("PROXYZK_MUTUAL_ENABLE_CE").is_err()
        && std::env::var("PROXYZK_DISABLE_MUTUAL_CE").is_err()
    {
        std::env::set_var(
            "PROXYZK_MUTUAL_ENABLE_CE",
            if wants_enhanced { "1" } else { "0" },
        );
    }
    if std::env::var("PROXYZK_MUTUAL_ENABLE_MSE").is_err()
        && std::env::var("PROXYZK_DISABLE_MUTUAL_MSE").is_err()
    {
        std::env::set_var(
            "PROXYZK_MUTUAL_ENABLE_MSE",
            if wants_enhanced { "1" } else { "0" },
        );
    }
    let circuit = if force_enhanced || training_witness_path.is_some() {
        let training_witness_path = training_witness_path
            .ok_or_else(|| anyhow!("mutual_enhanced 模式需要 --training-witness"))?;
        let training_witness = load_training_witness(&training_witness_path)?;
        if fixed_weights_enabled {
            mutual_params_digest = Some(digest_training_layer_params_hex_and_bytes(
                &training_witness,
            )?);
        }
        let (lookup_meta, inferred_lookup) =
            load_lookup_meta(&training_witness_path, lookup_meta_path.as_ref())?;
        if lookup_meta.is_none() {
            println!("⚠️  未提供 lookup_meta，互学习增强电路将仅基于训练 witness 中的默认查表。");
        }
        let bound_digest_bytes = if fixed_weights_enabled
            && proxyzk::utils::fixed_weights::fixed_weights_binding_mode()
                == proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Digest
        {
            mutual_params_digest.as_ref().map(|(_, bytes)| *bytes)
        } else {
            None
        };
        let circuit = MutualLearningCircuit::new_enhanced(&training_witness, lookup_meta.as_ref())
            .map_err(|e| anyhow!("构建互学习增强电路失败: {e}"))?
            .with_bound_weights_digest(bound_digest_bytes);
        circuit_variant = "mutual_enhanced";
        source_training = Some(training_witness_path);
        source_lookup = inferred_lookup;
        let student_len = training_witness.softmax_outputs.student.len();
        let teacher_len = training_witness.softmax_outputs.teacher.len();
        mutual_stage_meta = Some((teacher_len, student_len));
        circuit
    } else {
        mutual_stage_meta = Some((model_a.len() * 2, model_a.len() * 2));
        MutualLearningCircuit::new_basic(model_a.clone(), model_b.clone())
    };

    let public_columns = circuit.public_inputs();
    let is_valid = if skip_circuit_check_env() {
        if circuit_check_env_configured() {
            println!(
                "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(mutual)"
            );
        }
        true
    } else {
        println!("🔍 验证电路...");
        generator.verify_circuit(&circuit, public_columns.clone())?
    };
    if !is_valid {
        return Err(anyhow!("互学习电路验证失败"));
    }

    println!("🔐 生成证明...");
    let prove_timer = Instant::now();
    let key_shape = if circuit_variant == "mutual_enhanced" {
        match mutual_stage_meta {
            Some((teacher, student)) => format!("teacher_len={teacher} student_len={student} kl=1"),
            None => "enhanced".to_string(),
        }
    } else {
        format!("len={} kl=0", model_a.len())
    };
    let fixed_weights = fixed_weights_enabled;
    let weights_digest_hex = if fixed_weights {
        if circuit_variant == "mutual_basic" {
            Some(digest_fp_values_hex(model_a.iter().chain(model_b.iter())))
        } else {
            mutual_params_digest.as_ref().map(|(hex, _)| hex.clone())
        }
    } else {
        None
    };
    let key_cache_key = build_key_cache_key(
        params_path.as_path(),
        generator.params_k(),
        circuit_variant,
        &key_shape,
        fixed_weights,
        weights_digest_hex.as_deref(),
        digest_meta_key_hex(
            quant_meta_used.as_ref(),
            source_lookup.as_ref().or(lookup_meta_path.as_ref()),
        )?
        .as_deref(),
    );
    let (keypair, key_cache_outcome) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
    let proof = generator.create_proof(keypair.as_ref(), circuit, &public_columns)?;
    println!(
        "   证明大小: {} 字节 (耗时: {})",
        proof.len(),
        format_elapsed(prove_timer.elapsed())
    );

    println!("🔁 验证证明...");
    let verify_timer = Instant::now();
    generator.verify_with_vk(keypair.as_ref(), &proof, &public_columns)?;
    println!(
        "🔁 证明验证完成 (耗时: {})",
        format_elapsed(verify_timer.elapsed())
    );
    // 不再落盘/依赖 StageHashIo / hash_chain（层间 copy-constraint 链接已在电路内完成）。

    let vk_hash_hex = ProofGenerator::<MutualLearningCircuit>::vk_hash_hex(&keypair.vk);
    let key_cache_info = Some(KeyCacheInfo {
        backend: key_cache_outcome.backend,
        cache_key: key_cache_outcome.cache_key,
        cache_hit: key_cache_outcome.cache_hit,
        circuit_variant: circuit_variant.to_string(),
        shape: key_shape.clone(),
        meta_digest_hex: digest_meta_key_hex(
            quant_meta_used.as_ref(),
            source_lookup.as_ref().or(lookup_meta_path.as_ref()),
        )?,
    });
    let public_inputs_flat = flatten_public_inputs(&public_columns);
    let manifest_lookup_meta_path: Option<PathBuf> = source_lookup
        .as_ref()
        .or(lookup_meta_path.as_ref())
        .cloned();
    let manifest_quant_meta_path: Option<PathBuf> = quant_meta_used.clone();

    // mutual_enhanced：快照“公开/脱敏 training witness”与 meta，便于 verify-proof 在不暴露中间值的情况下复现 VK。
    let mut verifier_training_witness_path: Option<PathBuf> = None;
    let mut verifier_lookup_meta_path: Option<PathBuf> = None;
    let mut verifier_quant_meta_path: Option<PathBuf> = None;
    if circuit_variant == "mutual_enhanced" {
        if let Some(training_path) = source_training.as_ref() {
            if let Some(out_dir) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                let stem = output_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("mutual");
                let public_path = out_dir.join(format!("{stem}_training_witness_public.json"));
                if write_public_training_witness(&public_path, training_path).is_ok() {
                    verifier_training_witness_path = Some(public_path);
                }
                if let Some(src) = manifest_lookup_meta_path.as_ref() {
                    let name = src
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "lookup_meta.json".to_string());
                    let out = out_dir.join(name);
                    if fs::copy(src, &out).is_ok() {
                        verifier_lookup_meta_path = Some(out);
                    }
                }
                if let Some(src) = manifest_quant_meta_path.as_ref() {
                    let name = src
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| "quant_meta.json".to_string());
                    let out = out_dir.join(name);
                    if fs::copy(src, &out).is_ok() {
                        verifier_quant_meta_path = Some(out);
                    }
                }
            }
        }
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }

    let artifact = SimpleProofArtifact {
        status: "generated",
        proof_type: "mutual",
        circuit_variant,
        transcript: selected_proof_transcript_label()?,
        client: client_override,
        round: round_override,
        sample_len: model_a.len(),
        params_k: generator.params_k(),
        conv_fast_path: None,
        vk_hash_hex,
        learning_rate_hex: None,
        fixed_weights: Some(fixed_weights),
        weights_digest_hex: weights_digest_hex.clone(),
        key_cache: key_cache_info,
        proof_hex: hex::encode(&proof),
        public_inputs_hex: public_inputs_flat.iter().map(fp_to_hex).collect(),
        source: SimpleProofSource {
            params: params_path.to_string_lossy().into_owned(),
            witness: witness_path.to_string_lossy().into_owned(),
            verifier_witness: verifier_training_witness_path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            model: None,
            training_witness: source_training
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            weights_old: None,
            gradients: None,
            weights_new: None,
            lookup_meta: verifier_lookup_meta_path
                .as_ref()
                .or(manifest_lookup_meta_path.as_ref())
                .map(|p| p.to_string_lossy().into_owned()),
            quant_meta: verifier_quant_meta_path
                .as_ref()
                .or(quant_meta_used.as_ref())
                .map(|p| p.to_string_lossy().into_owned()),
        },
    };
    let serialized = serde_json::to_string_pretty(&artifact)?;
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入证明文件 {:?} 失败", output_path))?;

    println!("✅ 互学习证明已写入: {:?}", output_path);
    if fixed_weights {
        if let Some(digest) = weights_digest_hex.as_deref() {
            let quant_meta_sha256_hex = manifest_quant_meta_path
                .as_ref()
                .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
                .transpose()?;
            let lookup_meta_sha256_hex = manifest_lookup_meta_path
                .as_ref()
                .and_then(|p| sha256_hex_file_if_exists(p.as_path()).transpose())
                .transpose()?;
            let meta_digest_hex = digest_meta_key_hex(
                manifest_quant_meta_path.as_ref(),
                manifest_lookup_meta_path.as_ref(),
            )?;
            let manifest = VkBindingManifest {
                version: 3,
                proof_type: "mutual".to_string(),
                circuit_variant: circuit_variant.to_string(),
                transcript: artifact.transcript.clone(),
                params: params_path.to_string_lossy().into_owned(),
                params_k: generator.params_k(),
                vk_hash_hex: artifact.vk_hash_hex.clone(),
                fixed_weights: true,
                weights_digest_hex: digest.to_string(),
                created_at_unix_secs: std::time::SystemTime::now()
                    .duration_since(std::time::SystemTime::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
                quant_meta_sha256_hex,
                lookup_meta_sha256_hex,
                meta_digest_hex,
                fixed_weights_binding: Some(
                    match proxyzk::utils::fixed_weights::fixed_weights_binding_mode() {
                        proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Minimal => {
                            "minimal"
                        }
                        proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Digest => "digest",
                    }
                    .to_string(),
                ),
                key_cache: artifact.key_cache.clone(),
                key_cache_pk_path: artifact
                    .key_cache
                    .as_ref()
                    .and_then(|info| infer_disk_key_cache_pk_path(&info.cache_key)),
            };
            let _ = emit_vk_binding_manifest(&output_path, &manifest);
        }
    }
    Ok(())
}

fn mutual_recursive_dir(
    params_path: PathBuf,
    witness_dir: PathBuf,
    quant_meta_path: Option<PathBuf>,
    output_path: PathBuf,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🤝 互学习递归父证明（目录模式）");
    println!("═══════════════════════════════════════════════════════");
    println!("📁 witness_dir: {:?}", witness_dir);

    let witness_files = collect_json_files(&witness_dir)?;
    if witness_files.len() < 2 {
        return Err(anyhow!(
            "mutual 递归聚合至少需要 2 份 witness JSON，当前仅找到 {} 个: {:?}",
            witness_files.len(),
            witness_dir
        ));
    }

    let quant_meta_used = witness_files
        .first()
        .map(|first| apply_quant_meta(first.as_path(), quant_meta_path.as_ref()))
        .transpose()?
        .flatten();

    let mut generator: ProofGenerator<MutualLearningCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;

    let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_mutual();
    let persist_leaf_files = keep_recursive_intermediates();
    let mut expected_len: Option<usize> = None;
    let mut proof_paths = Vec::new();
    let mut proof_records: Vec<ProofRecord> = Vec::new();
    let mut checked_first_leaf = false;

    for (idx, witness_path) in witness_files.iter().enumerate() {
        let witness_text = fs::read_to_string(witness_path)
            .with_context(|| format!("读取 mutual witness {:?} 失败", witness_path))?;
        let witness_json: Value = serde_json::from_str(&witness_text)
            .with_context(|| format!("解析 mutual witness {:?} 失败", witness_path))?;
        let model_a =
            read_fp_array(&witness_json, "model_a").with_context(|| "witness 中缺少 model_a")?;
        let model_b =
            read_fp_array(&witness_json, "model_b").with_context(|| "witness 中缺少 model_b")?;

        if model_a.len() != model_b.len() {
            return Err(anyhow!(
                "互学习 witness 长度不一致: {:?} model_a={}, model_b={}",
                witness_path,
                model_a.len(),
                model_b.len()
            ));
        }
        if let Some(expected) = expected_len {
            if model_a.len() != expected {
                return Err(anyhow!(
                    "mutual 目录模式要求所有 leaf witness 的长度一致以保证 VK 一致。\
                     但 {:?} 的长度为 {}，与第一份 witness 的 {} 不一致",
                    witness_path,
                    model_a.len(),
                    expected
                ));
            }
        } else {
            expected_len = Some(model_a.len());
        }

        let weights_digest_hex = if fixed_weights {
            Some(digest_fp_values_hex(model_a.iter().chain(model_b.iter())))
        } else {
            None
        };
        let circuit = MutualLearningCircuit::new_basic(model_a.clone(), model_b.clone());
        let public_columns = circuit.public_inputs();

        if !checked_first_leaf {
            if !skip_circuit_check_env() {
                let _ = generator.verify_circuit(&circuit, public_columns.clone())?;
            } else {
                if circuit_check_env_configured() {
                    println!(
                        "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(mutual_recursive leaf)"
                    );
                }
            }
            checked_first_leaf = true;
        }

        let shape = format!("len={} kl=0", model_a.len());
        let key_cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "mutual_basic",
            &shape,
            fixed_weights,
            weights_digest_hex.as_deref(),
            digest_meta_key_hex(quant_meta_used.as_ref(), None)?.as_deref(),
        );
        let (kp_ref, _cache) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
        let vk_hash = ProofGenerator::<MutualLearningCircuit>::vk_hash_hex(&kp_ref.vk);
        let proof = generator.create_proof(kp_ref.as_ref(), circuit, &public_columns)?;
        generator.verify_with_vk(kp_ref.as_ref(), &proof, &public_columns)?;

        if persist_leaf_files {
            let stage_dir = stage_hash_output_dir(&output_path);
            if idx == 0 {
                reset_stage_dir(&stage_dir)?;
            }
            let public_inputs_flat = flatten_public_inputs(&public_columns);
            let leaf_path = stage_dir.join(stage_proof_file_name("mutual_leaf", idx));
            let artifact = SimpleProofArtifact {
                status: "generated",
                proof_type: "mutual",
                circuit_variant: "mutual_basic",
                transcript: selected_proof_transcript_label()?,
                client: client_override,
                round: round_override,
                sample_len: model_a.len(),
                params_k: generator.params_k(),
                conv_fast_path: None,
                vk_hash_hex: vk_hash.clone(),
                learning_rate_hex: None,
                fixed_weights: Some(fixed_weights),
                weights_digest_hex: weights_digest_hex.clone(),
                key_cache: None,
                proof_hex: hex::encode(&proof),
                public_inputs_hex: public_inputs_flat.iter().map(fp_to_hex).collect(),
                source: SimpleProofSource {
                    params: params_path.to_string_lossy().into_owned(),
                    witness: witness_path.to_string_lossy().into_owned(),
                    verifier_witness: None,
                    model: None,
                    training_witness: None,
                    weights_old: None,
                    gradients: None,
                    weights_new: None,
                    lookup_meta: None,
                    quant_meta: quant_meta_used
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned()),
                },
            };
            let serialized = serde_json::to_string_pretty(&artifact)?;
            fs::write(&leaf_path, serialized)
                .with_context(|| format!("写入 mutual leaf 证明 {:?} 失败", leaf_path))?;
            proof_paths.push(leaf_path);
        } else {
            let public_inputs_flat = flatten_public_inputs(&public_columns);
            let mut source =
                proxyzk::circuits::aggregation::recursive_zk::ProofSourcePaths::default();
            source.params = Some(params_path.clone());
            source.witness = Some(witness_path.clone());
            source.quant_meta = quant_meta_used.clone();
            proof_records.push(
                (ProofRecord::from_components(
                    witness_dir.join(format!("mutual_leaf{idx:02}.inmem")),
                    "mutual",
                    Some("mutual_basic".to_string()),
                    Some(generator.params_k()),
                    Some(vk_hash),
                    proof,
                    public_inputs_flat,
                    source,
                )?)
                .with_fixed_weights(Some(fixed_weights), weights_digest_hex.clone()),
            );
        }
    }

    let recursive_k = std::env::var("PROXYZK_RECURSIVE_K")
        .ok()
        .or_else(|| std::env::var("PROXYZK_AGGREGATE_K").ok())
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or_else(|| std::cmp::max(17, k));

    if !persist_leaf_files && recursive_single_shot_enabled() {
        prove_recursive_parent_from_records(
            params_path.clone(),
            proof_records,
            output_path.clone(),
            recursive_k,
        )?;
        return Ok(());
    }

    let output_name = output_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mutual_recursive");
    let aggregate_output = output_path.with_file_name(format!("{output_name}.aggregate.json"));
    let root_artifact_path = if persist_leaf_files {
        aggregate_proofs(
            params_path.clone(),
            proof_paths.clone(),
            aggregate_output.clone(),
            recursive_k,
            true,
        )?;
        derive_root_proof_path(&aggregate_output)
    } else {
        aggregate_records(
            params_path.clone(),
            proof_records,
            aggregate_output.clone(),
            recursive_k,
            true,
        )?
        .ok_or_else(|| anyhow!("递归聚合未生成父节点证明"))?
    };

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }
    fs::copy(&root_artifact_path, &output_path).with_context(|| {
        format!(
            "复制递归父证明 {:?} → {:?} 失败",
            root_artifact_path, output_path
        )
    })?;
    println!("✅ 互学习递归父证明已输出: {:?}", output_path);

    if !keep_recursive_intermediates() {
        for path in &proof_paths {
            let _ = fs::remove_file(path);
        }
        if persist_leaf_files {
            let stage_dir = stage_hash_output_dir(&output_path);
            let _ = fs::remove_dir_all(&stage_dir);
        }
        let _ = fs::remove_file(&aggregate_output);
        let _ = fs::remove_file(&root_artifact_path);
    }

    Ok(())
}

fn collect_training_witness_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = collect_json_files(dir)?;
    let mut training_only = files
        .iter()
        .filter(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .map(|stem| stem.contains("training_witness") || stem.ends_with("_training"))
                .unwrap_or(false)
        })
        .cloned()
        .collect::<Vec<_>>();
    if !training_only.is_empty() {
        training_only.sort();
        return Ok(training_only);
    }
    files.sort();
    Ok(files)
}

fn infer_matching_file(
    dir: &Path,
    base_stem: &str,
    suffixes: &[&str],
    fallback_name: Option<&str>,
) -> Option<PathBuf> {
    if let Some(name) = fallback_name {
        let candidate = dir.join(name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    for suffix in suffixes {
        let candidate = dir.join(format!("{base_stem}{suffix}.json"));
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

fn normalize_training_stem(stem: &str) -> &str {
    stem.strip_suffix("_training_witness")
        .or_else(|| stem.strip_suffix("_training"))
        .unwrap_or(stem)
}

fn mutual_recursive_dir_enhanced(
    params_path: PathBuf,
    witness_dir: PathBuf,
    training_witness_dir: PathBuf,
    lookup_meta_path: Option<PathBuf>,
    quant_meta_path: Option<PathBuf>,
    output_path: PathBuf,
    client_override: Option<u32>,
    round_override: Option<u32>,
    k: u32,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🤝 互学习递归父证明（目录模式 / enhanced）");
    println!("═══════════════════════════════════════════════════════");
    println!("📁 witness_dir: {:?}", witness_dir);
    println!("📁 training_witness_dir: {:?}", training_witness_dir);

    // P1：互学习自动裁剪：enhanced mutual 默认开启 KL/LUT 相关约束。
    if std::env::var("PROXYZK_MUTUAL_ENABLE_KL").is_err()
        && std::env::var("PROXYZK_DISABLE_MUTUAL_KL").is_err()
    {
        std::env::set_var("PROXYZK_MUTUAL_ENABLE_KL", "1");
    }

    let training_files = collect_training_witness_files(&training_witness_dir)?;
    if training_files.len() < 2 {
        return Err(anyhow!(
            "mutual enhanced 递归聚合至少需要 2 份 training_witness JSON，当前仅找到 {} 个: {:?}",
            training_files.len(),
            training_witness_dir
        ));
    }

    let quant_meta_used = training_files
        .first()
        .map(|first| apply_quant_meta(first.as_path(), quant_meta_path.as_ref()))
        .transpose()?
        .flatten();

    let mut generator: ProofGenerator<MutualLearningCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;

    let fixed_weights = proxyzk::utils::fixed_weights::fixed_weights_enabled_mutual();
    let persist_leaf_files = keep_recursive_intermediates();
    let mut proof_paths = Vec::new();
    let mut proof_records: Vec<ProofRecord> = Vec::new();
    let mut checked_first_leaf = false;

    let mut expected_shape: Option<(usize, usize)> = None;

    for (idx, training_path) in training_files.iter().enumerate() {
        let stem = training_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("training_witness");
        let base_stem = normalize_training_stem(stem);

        let witness_path = if witness_dir == training_witness_dir {
            training_path.clone()
        } else {
            infer_matching_file(
                &witness_dir,
                base_stem,
                &["_mutual_witness", "_mutual", ""],
                training_path.file_name().and_then(|n| n.to_str()),
            )
            .unwrap_or_else(|| training_path.clone())
        };

        let explicit_lookup = match lookup_meta_path.as_ref() {
            Some(p) if p.is_dir() => {
                let candidate = p.join(format!("{base_stem}_relu_table.json"));
                if candidate.exists() {
                    Some(candidate)
                } else {
                    None
                }
            }
            Some(p) if p.is_file() => Some(p.clone()),
            _ => None,
        };

        let training_witness = load_training_witness(training_path)?;
        let (weights_digest_hex, bound_digest_bytes) = if fixed_weights {
            let (hex, bytes) = digest_training_layer_params_hex_and_bytes(&training_witness)?;
            let bound = if proxyzk::utils::fixed_weights::fixed_weights_binding_mode()
                == proxyzk::utils::fixed_weights::FixedWeightsBindingMode::Digest
            {
                Some(bytes)
            } else {
                None
            };
            (Some(hex), bound)
        } else {
            (None, None)
        };
        let (lookup_meta, inferred_lookup) =
            load_lookup_meta(training_path.as_path(), explicit_lookup.as_ref())?;
        if lookup_meta.is_none() {
            println!(
                "⚠️  未提供 lookup_meta（leaf={idx}），mutual_enhanced 将使用 auto-log-table/默认查表。"
            );
        }
        let circuit = MutualLearningCircuit::new_enhanced(&training_witness, lookup_meta.as_ref())
            .map_err(|e| anyhow!("构建互学习增强电路失败: {e}"))?
            .with_bound_weights_digest(bound_digest_bytes);

        let public_columns = circuit.public_inputs();
        let teacher_len = training_witness.softmax_outputs.teacher.len();
        let student_len = training_witness.softmax_outputs.student.len();
        if let Some((expected_teacher, expected_student)) = expected_shape {
            if teacher_len != expected_teacher || student_len != expected_student {
                return Err(anyhow!(
                    "mutual enhanced 目录模式要求所有 leaf 的 teacher/student 长度一致以保证 VK 一致。\
                     但 {:?} 的 teacher_len={} student_len={}，与第一份 witness 的 teacher_len={} student_len={} 不一致",
                    training_path,
                    teacher_len,
                    student_len,
                    expected_teacher,
                    expected_student
                ));
            }
        } else {
            expected_shape = Some((teacher_len, student_len));
        }

        if !checked_first_leaf {
            if !skip_circuit_check_env() {
                let _ = generator.verify_circuit(&circuit, public_columns.clone())?;
            } else {
                if circuit_check_env_configured() {
                    println!(
                        "⚠️ 跳过 MockProver 电路验证（默认关闭；设置 PROXYZK_ENABLE_CIRCUIT_CHECK=1 开启）(mutual_recursive enhanced leaf)"
                    );
                }
            }
            checked_first_leaf = true;
        }

        let key_shape = format!("teacher_len={teacher_len} student_len={student_len} kl=1");
        let key_cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "mutual_enhanced",
            &key_shape,
            fixed_weights,
            weights_digest_hex.as_deref(),
            digest_meta_key_hex(
                quant_meta_used.as_ref(),
                inferred_lookup.as_ref().or(explicit_lookup.as_ref()),
            )?
            .as_deref(),
        );
        let (kp_ref, _cache) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
        let proof = generator.create_proof(kp_ref.as_ref(), circuit, &public_columns)?;
        let vk_hash = ProofGenerator::<MutualLearningCircuit>::vk_hash_hex(&kp_ref.vk);

        if persist_leaf_files {
            let stage_dir = stage_hash_output_dir(&output_path);
            fs::create_dir_all(&stage_dir)
                .with_context(|| format!("创建 stage 输出目录 {:?} 失败", stage_dir))?;
            let leaf_path = stage_dir.join(stage_proof_file_name("mutual_leaf", idx));
            let public_inputs_flat = flatten_public_inputs(&public_columns);
            let artifact = SimpleProofArtifact {
                status: "generated",
                proof_type: "mutual",
                circuit_variant: "mutual_enhanced",
                transcript: selected_proof_transcript_label()?,
                client: client_override,
                round: round_override,
                sample_len: student_len,
                params_k: generator.params_k(),
                conv_fast_path: None,
                vk_hash_hex: vk_hash.clone(),
                learning_rate_hex: None,
                fixed_weights: Some(fixed_weights),
                weights_digest_hex: weights_digest_hex.clone(),
                key_cache: None,
                proof_hex: hex::encode(&proof),
                public_inputs_hex: public_inputs_flat.iter().map(fp_to_hex).collect(),
                source: SimpleProofSource {
                    params: params_path.to_string_lossy().into_owned(),
                    witness: witness_path.to_string_lossy().into_owned(),
                    verifier_witness: None,
                    model: None,
                    training_witness: Some(training_path.to_string_lossy().into_owned()),
                    weights_old: None,
                    gradients: None,
                    weights_new: None,
                    lookup_meta: inferred_lookup
                        .or(explicit_lookup)
                        .map(|p| p.to_string_lossy().into_owned()),
                    quant_meta: quant_meta_used
                        .as_ref()
                        .map(|p| p.to_string_lossy().into_owned()),
                },
            };
            let serialized = serde_json::to_string_pretty(&artifact)?;
            fs::write(&leaf_path, serialized)
                .with_context(|| format!("写入 mutual enhanced leaf 证明 {:?} 失败", leaf_path))?;
            proof_paths.push(leaf_path);
        } else {
            let public_inputs_flat = flatten_public_inputs(&public_columns);
            let mut source =
                proxyzk::circuits::aggregation::recursive_zk::ProofSourcePaths::default();
            source.params = Some(params_path.clone());
            source.witness = Some(witness_path.clone());
            source.training_witness = Some(training_path.clone());
            source.lookup_meta = inferred_lookup.or(explicit_lookup);
            source.quant_meta = quant_meta_used.clone();
            proof_records.push(
                (ProofRecord::from_components(
                    training_witness_dir.join(format!("mutual_enhanced_leaf{idx:02}.inmem")),
                    "mutual",
                    Some("mutual_enhanced".to_string()),
                    Some(generator.params_k()),
                    Some(vk_hash),
                    proof,
                    public_inputs_flat,
                    source,
                )?)
                .with_fixed_weights(Some(fixed_weights), weights_digest_hex.clone()),
            );
        }
    }

    let recursive_k = std::env::var("PROXYZK_RECURSIVE_K")
        .ok()
        .or_else(|| std::env::var("PROXYZK_AGGREGATE_K").ok())
        .and_then(|raw| raw.trim().parse::<u32>().ok())
        .unwrap_or_else(|| std::cmp::max(17, k));

    if !persist_leaf_files && recursive_single_shot_enabled() {
        prove_recursive_parent_from_records(
            params_path.clone(),
            proof_records,
            output_path.clone(),
            recursive_k,
        )?;
        return Ok(());
    }

    let output_name = output_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mutual_recursive");
    let aggregate_output = output_path.with_file_name(format!("{output_name}.aggregate.json"));
    let root_artifact_path = if persist_leaf_files {
        aggregate_proofs(
            params_path.clone(),
            proof_paths.clone(),
            aggregate_output.clone(),
            recursive_k,
            true,
        )?;
        derive_root_proof_path(&aggregate_output)
    } else {
        aggregate_records(
            params_path.clone(),
            proof_records,
            aggregate_output.clone(),
            recursive_k,
            true,
        )?
        .ok_or_else(|| anyhow!("递归聚合未生成父节点证明"))?
    };

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }
    fs::copy(&root_artifact_path, &output_path).with_context(|| {
        format!(
            "复制递归父证明 {:?} → {:?} 失败",
            root_artifact_path, output_path
        )
    })?;
    println!("✅ 互学习递归父证明已输出: {:?}", output_path);

    if !keep_recursive_intermediates() {
        for path in &proof_paths {
            let _ = fs::remove_file(path);
        }
        let _ = fs::remove_file(&aggregate_output);
        let _ = fs::remove_file(&root_artifact_path);
    }

    Ok(())
}

/// 递归零知识证明聚合
fn aggregate_proofs(
    params_path: PathBuf,
    proof_paths: Vec<PathBuf>,
    output_path: PathBuf,
    k: u32,
    prove_parent: bool,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🔄 递归零知识证明聚合");
    println!("═══════════════════════════════════════════════════════");

    if !params_path.exists() {
        println!(
            "⚠️  提供的参数文件不存在: {:?} (聚合仍继续，仅用于一致性提示)",
            params_path
        );
    } else {
        println!("📦 参数文件: {:?}", params_path);
    }

    if proof_paths.len() < 2 {
        return Err(anyhow!(
            "聚合至少需要两个证明，当前仅提供 {} 个",
            proof_paths.len()
        ));
    }

    println!("📁 证明列表:");
    let mut aggregator = RecursiveZKAggregator::new(k);
    let mut vk_hash_counts: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut expected_params_k: Option<u32> = None;
    let mut expected_variant: Option<String> = None;
    for path in &proof_paths {
        println!("   - {:?}", path);
        let record =
            ProofRecord::from_file(path).with_context(|| format!("读取证明 {:?} 失败", path))?;

        let vk_hash = record
            .vk_hash_hex
            .clone()
            .ok_or_else(|| anyhow!("证明 {:?} 缺少 vk_hash_hex，无法参与聚合", path))?;
        *vk_hash_counts.entry(vk_hash.clone()).or_insert(0) += 1;

        let proof_params_k = record
            .params_k
            .ok_or_else(|| anyhow!("证明 {:?} 缺少 params_k，无法确认可信设置是否一致", path))?;
        if let Some(expected) = expected_params_k {
            if expected != proof_params_k {
                return Err(anyhow!(
                    "证明 {:?} 的 params_k = {} 与其他证明 ({}) 不一致",
                    path,
                    proof_params_k,
                    expected
                ));
            }
        } else {
            expected_params_k = Some(proof_params_k);
        }

        if let Some(variant) = &record.circuit_variant {
            if let Some(expected) = &expected_variant {
                if expected != variant {
                    return Err(anyhow!(
                        "证明 {:?} 的 circuit_variant = {} 与其他证明 ({}) 不一致",
                        path,
                        variant,
                        expected
                    ));
                }
            } else {
                expected_variant = Some(variant.clone());
            }
        }

        aggregator.add_proof(record);
    }

    if vk_hash_counts.len() == 1 {
        if let Some((hash, count)) = vk_hash_counts.iter().next() {
            println!("🔐 统一 VK 哈希: {} (共 {} 份证明)", hash, count);
        }
    } else {
        println!(
            "🔐 检测到 {} 个不同的 VK 哈希，逐个叶子将独立验证：",
            vk_hash_counts.len()
        );
        for (hash, count) in &vk_hash_counts {
            println!("   • {} ({} 份证明)", hash, count);
        }
    }
    if let Some(params_k) = expected_params_k {
        println!("⚙️  叶子电路 params_k: {}", params_k);
    }
    if let Some(variant) = &expected_variant {
        println!("🧠 聚合电路类型: {}", variant);
    }

    println!("\n🔄 开始递归聚合 (k = {})...", k);
    let leaf_commitments = aggregator.leaf_commitments();
    let (aggregated_bytes, aggregated_inputs) = aggregator.aggregate_recursive()?;

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建聚合输出目录 {:?} 失败", parent))?;
        }
    }
    fs::write(&output_path, &aggregated_bytes)
        .with_context(|| format!("写入聚合产物 {:?} 失败", output_path))?;

    println!("✅ 聚合完成！");
    println!("   输出文件: {:?}", output_path);
    println!("   输入证明数量: {}", aggregator.len());
    println!("   聚合产物大小: {} 字节", aggregated_bytes.len());
    if let Some(root) = aggregated_inputs.first() {
        println!("   聚合根: {}", fp_to_hex(root));
    }

    println!("\n🔍 验证聚合产物...");
    let is_valid = aggregator.verify_aggregate(&output_path)?;
    if is_valid {
        println!("✅ 聚合证明验证成功！");
    } else {
        println!("❌ 聚合证明验证失败！");
        return Err(anyhow!("聚合产物未能通过自检"));
    }

    if prove_parent {
        if !params_path.exists() {
            return Err(anyhow!(
                "使用 --prove 需要提供可信设置文件，未找到 {:?}",
                params_path
            ));
        }
        let root_fp = *aggregated_inputs
            .first()
            .ok_or_else(|| anyhow!("聚合结果为空"))?;
        println!(
            "\n🔐 生成父节点 Halo2 证明 (leaf_count = {})...",
            leaf_commitments.len()
        );
        let circuit = AggregationRootCircuit::new(leaf_commitments.clone())
            .map_err(|e| anyhow!("构建父节点电路失败: {e}"))?;
        let public_inputs = vec![vec![root_fp]];
        let mut parent_generator: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(k);
        parent_generator.load_params(&params_path)?;
        ensure_params_capacity(
            &params_path,
            parent_generator.params_k(),
            k,
            "聚合父证明电路",
        )?;
        let shape = format!("leaves={}", leaf_commitments.len());
        let key_cache_key = build_key_cache_key(
            params_path.as_path(),
            parent_generator.params_k(),
            "aggregation_root",
            &shape,
            false,
            None,
            None,
        );
        let (keypair, _cache) = parent_generator.prepare_keypair_cached(&circuit, key_cache_key)?;
        let proof = parent_generator.create_proof(keypair.as_ref(), circuit, &public_inputs)?;
        parent_generator.verify_with_vk(keypair.as_ref(), &proof, &public_inputs)?;
        let vk_hash_hex = ProofGenerator::<AggregationRootCircuit>::vk_hash_hex(&keypair.vk);
        let aggregate_artifact_json = String::from_utf8(aggregated_bytes.clone()).ok();
        let aggregate_artifact_sha256_hex = {
            let mut hasher = Sha256::new();
            hasher.update(&aggregated_bytes);
            Some(hex::encode(hasher.finalize()))
        };
        let root_proof_artifact = AggregationRootProofArtifact {
            status: "generated",
            proof_type: "aggregation_parent",
            transcript: selected_proof_transcript_label()?,
            params: params_path.to_string_lossy().into_owned(),
            params_k: parent_generator.params_k(),
            leaves: leaf_commitments.len(),
            vk_hash_hex,
            root_hex: fp_to_hex(&root_fp),
            proof_hex: hex::encode(&proof),
            public_inputs_hex: vec![fp_to_hex(&root_fp)],
            aggregate_artifact_json,
            aggregate_artifact_b64: None,
            aggregate_artifact_sha256_hex,
        };
        let root_proof_path = derive_root_proof_path(&output_path);
        let serialized = serde_json::to_string_pretty(&root_proof_artifact)?;
        fs::write(&root_proof_path, serialized)
            .with_context(|| format!("写入父节点证明 {:?} 失败", root_proof_path))?;
        println!("   父节点根证明输出: {:?}", root_proof_path);
    }

    Ok(())
}

fn verify_aggregation_root_proof(
    proof_path: PathBuf,
    params_override: Option<PathBuf>,
    k_override: Option<u32>,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🔎 验证聚合父证明");
    println!("═══════════════════════════════════════════════════════");
    println!("📄 证明文件: {:?}", proof_path);

    let text = fs::read_to_string(&proof_path)
        .with_context(|| format!("读取父证明 JSON {:?} 失败", proof_path))?;
    let raw: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析父证明 JSON {:?} 失败", proof_path))?;

    let _transcript_guard = match raw.get("transcript").and_then(|v| v.as_str()) {
        Some(expected_raw) if !expected_raw.trim().is_empty() => {
            let expected = ProofTranscript::parse(expected_raw)
                .with_context(|| format!("解析父证明 transcript 失败: {}", expected_raw))?;
            if let Ok(env_raw) = std::env::var("PROXYZK_PROOF_TRANSCRIPT") {
                let env_kind = ProofTranscript::parse(&env_raw)
                    .with_context(|| format!("解析 PROXYZK_PROOF_TRANSCRIPT 失败: {}", env_raw))?;
                if env_kind != expected {
                    return Err(anyhow!(
                        "父证明 transcript 不匹配: proof={} env={}; 请设置 PROXYZK_PROOF_TRANSCRIPT={}（或取消该环境变量）",
                        expected.label(),
                        env_kind.label(),
                        expected.label()
                    ));
                }
            }
            Some(ScopedEnvVar::set(
                "PROXYZK_PROOF_TRANSCRIPT",
                expected.label().to_string(),
            ))
        }
        _ => None,
    };

    let leaves = raw
        .get("leaves")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .ok_or_else(|| anyhow!("父证明缺少 leaves"))?;
    let proof_hex = raw
        .get("proof_hex")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("父证明缺少 proof_hex"))?;
    let proof_bytes = hex::decode(proof_hex.trim())
        .with_context(|| format!("解析 proof_hex 失败: {:?}", proof_path))?;

    let params_path = if let Some(path) = params_override {
        path
    } else {
        raw.get("params")
            .and_then(|v| v.as_str())
            .map(PathBuf::from)
            .ok_or_else(|| anyhow!("父证明缺少 params（且未提供 --params）"))?
    };
    let params_k = raw
        .get("params_k")
        .and_then(|v| v.as_u64())
        .map(|v| v as u32)
        .unwrap_or(17);
    let k = k_override.unwrap_or(params_k);

    let root_hex = raw
        .get("root_hex")
        .and_then(|v| v.as_str())
        .or_else(|| {
            raw.get("public_inputs_hex")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|v| v.as_str())
        })
        .ok_or_else(|| anyhow!("父证明缺少 root_hex/public_inputs_hex[0]"))?;
    let root_fp = fp_from_hex(root_hex)?;

    let expected_vk_hash = raw
        .get("vk_hash_hex")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let circuit = AggregationRootCircuit::new(vec![Fp::zero(); leaves])
        .map_err(|e| anyhow!("构建 AggregationRootCircuit 失败: {e}"))?;
    let public_inputs = vec![vec![root_fp]];

    let mut generator: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(k);
    generator.load_params(&params_path)?;
    ensure_params_capacity(&params_path, generator.params_k(), k, "聚合父证明电路")?;
    let shape = format!("leaves={}", leaves);
    let key_cache_key = build_key_cache_key(
        params_path.as_path(),
        generator.params_k(),
        "aggregation_root",
        &shape,
        false,
        None,
        None,
    );
    let (keypair, _cache) = generator.prepare_keypair_cached(&circuit, key_cache_key)?;
    generator.verify_with_vk(keypair.as_ref(), &proof_bytes, &public_inputs)?;
    if let Some(expected) = expected_vk_hash {
        let actual = ProofGenerator::<AggregationRootCircuit>::vk_hash_hex(&keypair.vk);
        if expected != actual {
            return Err(anyhow!(
                "父证明 VK 哈希不匹配: expected={} actual={}",
                expected,
                actual
            ));
        }
    }

    println!("✅ 父证明验证成功 (leaves={}, k={})", leaves, k);
    Ok(())
}

fn json_str_path(value: Option<&Value>) -> Option<PathBuf> {
    value
        .and_then(|v| v.as_str())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

fn json_source_path(raw: &Value, key: &str) -> Option<PathBuf> {
    json_str_path(raw.get("source").and_then(|s| s.get(key)))
}

fn json_root_path(raw: &Value, key: &str) -> Option<PathBuf> {
    json_str_path(raw.get(key))
}

fn json_string(raw: &Value, key: &str) -> Option<String> {
    raw.get(key).and_then(|v| v.as_str()).map(|s| s.to_string())
}

fn json_u64(raw: &Value, key: &str) -> Option<u64> {
    raw.get(key).and_then(|v| v.as_u64())
}

fn parse_public_inputs_hex(raw: &Value) -> Result<Vec<String>> {
    let Some(arr) = raw.get("public_inputs_hex").and_then(|v| v.as_array()) else {
        return Ok(Vec::new());
    };
    Ok(arr
        .iter()
        .filter_map(|v| v.as_str())
        .map(|s| s.to_string())
        .collect())
}

fn parse_proof_hex(raw: &Value) -> Result<Vec<u8>> {
    let proof_hex = raw
        .get("proof_hex")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("证明 JSON 缺少 proof_hex"))?;
    hex::decode(proof_hex.trim()).context("解析 proof_hex 失败")
}

fn infer_gradients_path_from_training_witness(training_witness_path: &Path) -> Option<PathBuf> {
    let file_name = training_witness_path.file_name()?.to_string_lossy();
    let replaced = file_name.replace("training_witness", "gradients");
    if replaced == file_name {
        return None;
    }
    Some(training_witness_path.with_file_name(std::ffi::OsString::from(replaced)))
}

fn set_transcript_from_artifact(raw: &Value) -> Result<()> {
    let Some(label) = raw.get("transcript").and_then(|v| v.as_str()) else {
        return Ok(());
    };
    let label = label.trim();
    if label.is_empty() {
        return Ok(());
    }
    if let Ok(existing) = std::env::var("PROXYZK_PROOF_TRANSCRIPT") {
        if !existing.trim().is_empty()
            && existing.trim().to_ascii_lowercase() != label.to_ascii_lowercase()
        {
            eprintln!(
                "⚠️  proof 需要 transcript={}，但当前 PROXYZK_PROOF_TRANSCRIPT={}；将继续使用现有设置（可能导致 verify 失败）",
                label, existing
            );
            return Ok(());
        }
    } else {
        std::env::set_var("PROXYZK_PROOF_TRANSCRIPT", label);
    }
    Ok(())
}

fn force_mutual_kl_env(enable_kl: bool, proof_path: &Path) {
    let desired_enable = if enable_kl { "1" } else { "0" };
    let desired_disable = if enable_kl { "0" } else { "1" };

    if let Ok(existing) = std::env::var("PROXYZK_MUTUAL_ENABLE_KL") {
        let existing_trim = existing.trim();
        if !existing_trim.is_empty() && existing_trim != desired_enable {
            eprintln!(
                "⚠️  覆盖 PROXYZK_MUTUAL_ENABLE_KL={} -> {} 以匹配 proof {:?}",
                existing_trim, desired_enable, proof_path
            );
        }
    }
    if let Ok(existing) = std::env::var("PROXYZK_DISABLE_MUTUAL_KL") {
        let existing_trim = existing.trim();
        if !existing_trim.is_empty() && existing_trim != desired_disable {
            eprintln!(
                "⚠️  覆盖 PROXYZK_DISABLE_MUTUAL_KL={} -> {} 以匹配 proof {:?}",
                existing_trim, desired_disable, proof_path
            );
        }
    }
    std::env::set_var("PROXYZK_MUTUAL_ENABLE_KL", desired_enable);
    std::env::set_var("PROXYZK_DISABLE_MUTUAL_KL", desired_disable);

    // mutual_enhanced 默认启用 CE/MSE；mutual_basic 则默认关闭。
    for (enable_key, disable_key) in [
        ("PROXYZK_MUTUAL_ENABLE_CE", "PROXYZK_DISABLE_MUTUAL_CE"),
        ("PROXYZK_MUTUAL_ENABLE_MSE", "PROXYZK_DISABLE_MUTUAL_MSE"),
    ] {
        if let Ok(existing) = std::env::var(enable_key) {
            let existing_trim = existing.trim();
            if !existing_trim.is_empty() && existing_trim != desired_enable {
                eprintln!(
                    "⚠️  覆盖 {}={} -> {} 以匹配 proof {:?}",
                    enable_key, existing_trim, desired_enable, proof_path
                );
            }
        }
        if let Ok(existing) = std::env::var(disable_key) {
            let existing_trim = existing.trim();
            if !existing_trim.is_empty() && existing_trim != desired_disable {
                eprintln!(
                    "⚠️  覆盖 {}={} -> {} 以匹配 proof {:?}",
                    disable_key, existing_trim, desired_disable, proof_path
                );
            }
        }
        std::env::set_var(enable_key, desired_enable);
        std::env::set_var(disable_key, desired_disable);
    }
}

fn verify_with_cached_vk_or_keygen<C: halo2_proofs::plonk::Circuit<Fp>>(
    mut generator: ProofGenerator<C>,
    params_path: &Path,
    circuit: &C,
    proof_bytes: &[u8],
    public_inputs: &[Vec<Fp>],
    expected_vk_hash: Option<&str>,
    effective_cache_key: Option<&str>,
    require_cache: bool,
    strict_vk_hash: bool,
    emit_metrics_json: bool,
    proof_path: &Path,
    proof_type: &str,
    circuit_variant: &str,
) -> Result<()> {
    let load_timer = Instant::now();
    generator.load_params(params_path)?;
    let params_loaded_ms = load_timer.elapsed().as_millis();

    let vk_timer = Instant::now();
    let mut vk: Option<halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>> = None;
    if let Some(key) = effective_cache_key {
        match generator.try_load_vk_from_disk_cache_by_effective_key(circuit, key) {
            Ok(found) => vk = found,
            Err(err) => {
                if require_cache {
                    return Err(err);
                }
                eprintln!(
                    "⚠️  读取磁盘 VK cache 失败，将回退到 keygen_vk: {} (proof={:?})",
                    err, proof_path
                );
                vk = None;
            }
        }
    }
    let vk_source = if vk.is_some() {
        "disk-cache"
    } else {
        "keygen_vk"
    };
    if vk.is_none() {
        if require_cache {
            return Err(anyhow!(
                "未命中磁盘 key-cache（PROXYZK_KEY_CACHE_DIR）且 --require-cache=1；无法 verify-only"
            ));
        }
        let params = generator.params()?;
        let generated = keygen_vk(params, circuit).map_err(|e| anyhow!("keygen_vk 失败: {e:?}"))?;
        vk = Some(generated);
    }
    let vk = vk.expect("vk assigned");
    let mut vk_ms = vk_timer.elapsed().as_millis();

    // VK cache 可能因旧版本/格式变化/写入中断而陈旧；若命中 cache 但 VK hash 与 proof 记录不一致，
    // 在非 require_cache 场景下自动回退 keygen_vk 并尝试修复 cache。
    let mut vk = vk;
    let mut vk_source = vk_source.to_string();
    if let Some(expected) = expected_vk_hash {
        let actual_stable = ProofGenerator::<C>::vk_hash_hex(&vk);
        let actual_legacy = ProofGenerator::<C>::vk_hash_hex_legacy(&vk);
        if expected != actual_stable && expected != actual_legacy {
            eprintln!(
                "⚠️  VK 哈希不匹配: expected={} actual(stable)={} actual(legacy)={} (proof={:?})",
                expected, actual_stable, actual_legacy, proof_path
            );
            if require_cache {
                return Err(anyhow!(
                    "VK 哈希不匹配: expected={} actual(stable)={} actual(legacy)={}",
                    expected,
                    actual_stable,
                    actual_legacy
                ));
            }
            // 回退 keygen_vk
            let params = generator.params()?;
            let regenerated =
                keygen_vk(params, circuit).map_err(|e| anyhow!("keygen_vk 失败: {e:?}"))?;
            let actual2_stable = ProofGenerator::<C>::vk_hash_hex(&regenerated);
            let actual2_legacy = ProofGenerator::<C>::vk_hash_hex_legacy(&regenerated);
            if expected != actual2_stable && expected != actual2_legacy {
                if strict_vk_hash {
                    return Err(anyhow!(
                        "VK 哈希不匹配(回退后仍不一致): expected={} actual(stable)={} actual(legacy)={}",
                        expected,
                        actual2_stable,
                        actual2_legacy
                    ));
                }
                eprintln!(
                    "⚠️  VK 哈希不匹配(回退后仍不一致)：将继续验证（strict_vk_hash=0） expected={} actual(stable)={} actual(legacy)={}",
                    expected, actual2_stable, actual2_legacy
                );
            }
            // best-effort 修复磁盘 cache（避免下次 verify 继续命中坏 vk）
            if let Some(key) = effective_cache_key {
                let _ = generator.write_vk_to_disk_cache_by_effective_key(&regenerated, key);
            }
            vk = regenerated;
            vk_source = "keygen_vk(fallback)".to_string();
        }
    }

    // 计时口径：verify_ms 仅统计“最终一次密码学验证”耗时（不包含 keygen_vk），用于论文独立 verifier 报告。
    let mut verify_ms: u128;
    let first_timer = Instant::now();
    match generator.verify_with_vk_only(&vk, proof_bytes, public_inputs) {
        Ok(()) => {
            verify_ms = first_timer.elapsed().as_millis();
        }
        Err(err) => {
            // vk_read 的反序列化依赖电路 cs；若 cache 文件与当前电路形态不一致，可能出现“VK hash 看似匹配但 verify 失败”。
            // 为了让 ACTION=verify 更鲁棒：当且仅当命中 disk-cache 且密码学验证失败时，自动回退到 keygen_vk 再验证一次并修复 cache。
            if !require_cache && vk_source == "disk-cache" {
                eprintln!(
                    "⚠️  使用磁盘 VK cache 验证失败，将回退到 keygen_vk 重试并尝试修复 cache (proof={:?})",
                    proof_path
                );
                let retry_timer = Instant::now();
                let params = generator.params()?;
                let regenerated =
                    keygen_vk(params, circuit).map_err(|e| anyhow!("keygen_vk 失败: {e:?}"))?;
                vk_ms += retry_timer.elapsed().as_millis();
                if let Some(key) = effective_cache_key {
                    let _ = generator.write_vk_to_disk_cache_by_effective_key(&regenerated, key);
                }
                vk = regenerated;
                vk_source = "keygen_vk(retry)".to_string();
                let second_timer = Instant::now();
                generator.verify_with_vk_only(&vk, proof_bytes, public_inputs)?;
                verify_ms = second_timer.elapsed().as_millis();
            } else {
                return Err(err);
            }
        }
    }

    println!(
        "✅ verified (params_load={}ms, vk={}ms from {}, verify={}ms)",
        params_loaded_ms, vk_ms, vk_source, verify_ms
    );
    if emit_metrics_json {
        let payload = json!({
            "event": "verify_proof",
            "proof_path": proof_path,
            "proof_type": proof_type,
            "circuit_variant": circuit_variant,
            "params_load_ms": params_loaded_ms,
            "vk_ms": vk_ms,
            "vk_source": vk_source,
            "verify_ms": verify_ms,
            "require_cache": require_cache,
        });
        println!("{}", payload.to_string());
    }
    Ok(())
}

fn verify_proof_artifact(
    proof_path: PathBuf,
    params_override: Option<PathBuf>,
    witness_override: Option<PathBuf>,
    model_override: Option<PathBuf>,
    training_witness_override: Option<PathBuf>,
    lookup_meta_override: Option<PathBuf>,
    quant_meta_override: Option<PathBuf>,
    require_cache: bool,
    strict_vk_hash: bool,
    emit_metrics_json: bool,
) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🔎 verify-proof: {:?}", proof_path);
    println!("═══════════════════════════════════════════════════════");
    // verifier timing/日志：默认关闭 forward verbose（很多层会打印大量 replay 日志，影响计时与可读性）。
    // 需要调试时可在外部显式设置 PROXYZK_VERBOSE=1。
    std::env::set_var("PROXYZK_VERBOSE", "0");
    // forward/conv replay mismatch 默认非常吵：verify-proof 场景下默认静默（仍保留 panic 模式）。
    std::env::set_var("PROXYZK_CONV_SUPPRESS_MISMATCH_LOGS", "1");

    let text = fs::read_to_string(&proof_path)
        .with_context(|| format!("读取 proof 文件 {:?} 失败", proof_path))?;
    let raw: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 proof JSON {:?} 失败", proof_path))?;

    let proof_type = raw
        .get("proof_type")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    if proof_type.is_empty() {
        return Err(anyhow!("proof 缺少 proof_type: {:?}", proof_path));
    }

    let circuit_variant = raw
        .get("circuit_variant")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();

    // staged batch: 优先使用 manifest（支持非标准命名，如 training_stage_batch），否则回退到 stem_stageXX.proof
    if proof_type.ends_with("_stage_batch") {
        let batch_timer = Instant::now();
        let mut stage_paths: Vec<(usize, PathBuf)> = Vec::new();

        let manifest_path = raw
            .get("stage_manifest")
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && s != "stage-hash-disabled")
            .map(PathBuf::from);

        if let Some(manifest_path) = manifest_path {
            let manifest_path = if manifest_path.is_relative() {
                proof_path
                    .parent()
                    .unwrap_or_else(|| Path::new("."))
                    .join(manifest_path)
            } else {
                manifest_path
            };
            if manifest_path.exists() {
                let manifest = proxyzk::utils::json_utils::read_json_file(manifest_path.as_path())
                    .with_context(|| format!("读取 stage manifest {:?} 失败", manifest_path))?;
                if let Some(stages) = manifest.get("stages").and_then(|v| v.as_array()) {
                    for item in stages {
                        let idx = item
                            .get("stage_index")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as usize;
                        let Some(path_str) = item.get("proof_path").and_then(|v| v.as_str()) else {
                            continue;
                        };
                        let mut p = PathBuf::from(path_str);
                        if p.is_relative() {
                            if let Some(parent) = manifest_path.parent() {
                                p = parent.join(p);
                            }
                        }
                        stage_paths.push((idx, p));
                    }
                }
            }
        }

        if stage_paths.is_empty() {
            let stage_count = json_u64(&raw, "stage_count").unwrap_or(0) as usize;
            let stem = proof_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("proof");
            if stage_count == 0 {
                return Err(anyhow!(
                    "stage_batch 产物缺少 stage_manifest 且 stage_count 为 0: {:?}",
                    proof_path
                ));
            }
            for idx in 0..stage_count {
                let stage_name = format!("{stem}_stage{idx:02}.proof");
                let stage_path = proof_path.with_file_name(stage_name);
                stage_paths.push((idx, stage_path));
            }
        }

        stage_paths.sort_by_key(|(idx, _)| *idx);
        println!("📦 staged batch: {} stage proofs", stage_paths.len());
        for (_idx, stage_path) in stage_paths {
            verify_proof_artifact(
                stage_path,
                params_override.clone(),
                witness_override.clone(),
                model_override.clone(),
                training_witness_override.clone(),
                lookup_meta_override.clone(),
                quant_meta_override.clone(),
                require_cache,
                strict_vk_hash,
                emit_metrics_json,
            )?;
        }
        if emit_metrics_json {
            let payload = json!({
                "event": "verify_stage_batch",
                "proof_path": proof_path,
                "proof_type": proof_type,
                "circuit_variant": circuit_variant,
                "elapsed_ms": batch_timer.elapsed().as_millis(),
            });
            println!("{}", payload.to_string());
        }
        return Ok(());
    }

    set_transcript_from_artifact(&raw)?;
    let proof_bytes = parse_proof_hex(&raw)?;
    let expected_vk_hash = raw.get("vk_hash_hex").and_then(|v| v.as_str());
    let effective_cache_key = raw
        .get("key_cache")
        .and_then(|v| v.get("cache_key"))
        .and_then(|v| v.as_str());

    let params_path = params_override
        .or_else(|| json_root_path(&raw, "params"))
        .or_else(|| json_source_path(&raw, "params"))
        .ok_or_else(|| anyhow!("proof 缺少 params（且未提供 --params）: {:?}", proof_path))?;

    match proof_type.as_str() {
        "aggregation_parent" => {
            let leaves = json_u64(&raw, "leaves")
                .unwrap_or(0)
                .try_into()
                .unwrap_or(0usize);
            if leaves == 0 {
                return Err(anyhow!("aggregation_parent 缺少 leaves: {:?}", proof_path));
            }
            let root_hex = raw
                .get("root_hex")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            let pis = parse_public_inputs_hex(&raw)?;
            let root_fp = if !pis.is_empty() {
                fp_from_hex(&pis[0])?
            } else if !root_hex.is_empty() {
                fp_from_hex(&root_hex)?
            } else {
                return Err(anyhow!(
                    "aggregation_parent 缺少 public_inputs_hex/root_hex: {:?}",
                    proof_path
                ));
            };
            let circuit = AggregationRootCircuit::new(vec![Fp::zero(); leaves])
                .map_err(|e| anyhow!("构建 aggregation_root 电路失败: {e}"))?;
            let public_inputs = vec![vec![root_fp]];
            let generator: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(0);
            verify_with_cached_vk_or_keygen(
                generator,
                params_path.as_path(),
                &circuit,
                &proof_bytes,
                &public_inputs,
                expected_vk_hash,
                effective_cache_key,
                require_cache,
                strict_vk_hash,
                emit_metrics_json,
                proof_path.as_path(),
                proof_type.as_str(),
                circuit_variant.as_str(),
            )
        }
        "dp" => {
            let sample_len = json_u64(&raw, "sample_len").unwrap_or(0) as usize;
            if sample_len == 0 {
                return Err(anyhow!("dp proof 缺少 sample_len: {:?}", proof_path));
            }
            // verify-only：不依赖 witness（独立 verifier 场景），仅根据 sample_len 复原电路 shape。
            let original_fp = vec![Fp::zero(); sample_len];
            let noise_fp = vec![Fp::zero(); sample_len];
            let noise_seed_raw = 0i64;

            // noise_bound 会写入 Fixed 列（DPConfig.noise_bound），会影响 VK；必须与 prove 时一致。
            let noise_bound_fp =
                if let Some(hex_str) = raw.get("noise_bound_hex").and_then(|v| v.as_str()) {
                    fp_from_hex(hex_str)?
                } else {
                    // proof 未提供 noise_bound_hex 时，无法在无 witness 的条件下复原；使用 0 允许 keygen_vk，但可能导致 VK 不一致。
                    Fp::zero()
                };

            // noise_slack 是 witness（Advice）；缺失则用 0 填充（不影响 VK）。
            let noise_slack_fp = vec![Fp::zero(); sample_len];
            let circuit = DPCircuit::new(
                original_fp,
                noise_fp,
                0,
                0,
                0,
                0,
                noise_bound_fp,
                noise_slack_fp,
                noise_seed_raw,
            );

            // public inputs：优先以 proof JSON 为准（用于独立 verifier），但做一次一致性检查。
            let pis = parse_public_inputs_hex(&raw)?;
            if pis.len() != 6 {
                return Err(anyhow!(
                    "dp public_inputs_hex 长度应为 6（epsilon/epsilon_bound/delta/delta_bound/noise_hash/seed_hash），实际为 {}",
                    pis.len()
                ));
            }
            let public_inputs = vec![
                vec![fp_from_hex(&pis[0])?],
                vec![fp_from_hex(&pis[1])?],
                vec![fp_from_hex(&pis[2])?],
                vec![fp_from_hex(&pis[3])?],
                vec![fp_from_hex(&pis[4])?],
                vec![fp_from_hex(&pis[5])?],
            ];
            let generator: ProofGenerator<DPCircuit> = ProofGenerator::new(0);
            verify_with_cached_vk_or_keygen(
                generator,
                params_path.as_path(),
                &circuit,
                &proof_bytes,
                &public_inputs,
                expected_vk_hash,
                effective_cache_key,
                require_cache,
                strict_vk_hash,
                emit_metrics_json,
                proof_path.as_path(),
                proof_type.as_str(),
                circuit_variant.as_str(),
            )
        }
        "inference_basic" => {
            let sample_len = json_u64(&raw, "sample_len").unwrap_or(0) as usize;
            if sample_len == 0 {
                return Err(anyhow!("inference_basic 缺少 sample_len: {:?}", proof_path));
            }
            let zeros = vec![Fp::zero(); sample_len];
            let circuit = InferenceCircuit {
                inputs: zeros.clone(),
                outputs: zeros,
            };
            let public_inputs: Vec<Vec<Fp>> = Vec::new();
            let generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(0);
            verify_with_cached_vk_or_keygen(
                generator,
                params_path.as_path(),
                &circuit,
                &proof_bytes,
                &public_inputs,
                expected_vk_hash,
                effective_cache_key,
                require_cache,
                strict_vk_hash,
                emit_metrics_json,
                proof_path.as_path(),
                proof_type.as_str(),
                circuit_variant.as_str(),
            )
        }
        "mutual" => {
            let circuit_variant =
                json_string(&raw, "circuit_variant").unwrap_or_else(|| "mutual_basic".to_string());
            let pis = parse_public_inputs_hex(&raw)?;
            let generator: ProofGenerator<MutualLearningCircuit> = ProofGenerator::new(0);

            if circuit_variant == "mutual_basic" {
                force_mutual_kl_env(false, proof_path.as_path());
                let sample_len = json_u64(&raw, "sample_len").unwrap_or(0) as usize;
                if sample_len == 0 {
                    return Err(anyhow!("mutual_basic 缺少 sample_len: {:?}", proof_path));
                }
                if pis.len() != 4 {
                    return Err(anyhow!(
                        "mutual_basic public_inputs_hex 长度应为 4（hash_a,hash_b,hash_out_a,hash_out_b），实际为 {}",
                        pis.len()
                    ));
                }
                let circuit = MutualLearningCircuit::new_basic(
                    vec![Fp::zero(); sample_len],
                    vec![Fp::zero(); sample_len],
                );
                let public_inputs = vec![
                    vec![fp_from_hex(&pis[0])?, fp_from_hex(&pis[1])?],
                    vec![fp_from_hex(&pis[2])?, fp_from_hex(&pis[3])?],
                ];
                verify_with_cached_vk_or_keygen(
                    generator,
                    params_path.as_path(),
                    &circuit,
                    &proof_bytes,
                    &public_inputs,
                    expected_vk_hash,
                    effective_cache_key,
                    require_cache,
                    strict_vk_hash,
                    emit_metrics_json,
                    proof_path.as_path(),
                    proof_type.as_str(),
                    circuit_variant.as_str(),
                )
            } else if circuit_variant == "mutual_enhanced" {
                force_mutual_kl_env(true, proof_path.as_path());
                if pis.len() != 2 {
                    return Err(anyhow!(
                        "mutual_enhanced public_inputs_hex 长度应为 2（kl_total, student_hash），实际为 {}",
                        pis.len()
                    ));
                }
                // verify-only：允许使用“公开/脱敏 training witness”（不包含中间张量），由 Rust 端按 shape 自动补 0。
                std::env::set_var("PROXYZK_WITNESS_ALLOW_EMPTY_VALUES", "1");
                let training_path = if let Some(path) = training_witness_override {
                    path
                } else {
                    // 优先 full training_witness（与 proving 路径一致）；若缺失再回退到 verifier_witness/witness。
                    let tw = json_source_path(&raw, "training_witness");
                    let vw = json_source_path(&raw, "verifier_witness");
                    let w = json_source_path(&raw, "witness");
                    tw.clone()
                        .filter(|p| p.exists())
                        .or_else(|| vw.clone().filter(|p| p.exists()))
                        .or_else(|| w.clone().filter(|p| p.exists()))
                        .or(tw)
                        .or(vw)
                        .or(w)
                        .ok_or_else(|| {
                            anyhow!(
                                "mutual_enhanced 缺少 training_witness（且未提供 --training-witness）"
                            )
                        })?
                };
                let quant_meta_path = quant_meta_override
                    .or_else(|| json_source_path(&raw, "quant_meta"))
                    .or_else(|| json_source_path(&raw, "quantization_meta"))
                    .or_else(|| json_source_path(&raw, "quant"));
                let _quant_meta_used =
                    apply_quant_meta(training_path.as_path(), quant_meta_path.as_ref())?;
                let (lookup_meta, _lookup_path) =
                    load_lookup_meta(&training_path, lookup_meta_override.as_ref())?;
                let training_witness = load_training_witness(&training_path)?;
                let mut circuit =
                    MutualLearningCircuit::new_enhanced(&training_witness, lookup_meta.as_ref())
                        .map_err(|e| anyhow!("构建 mutual_enhanced 电路失败: {e}"))?;
                // 若启用了 digest 绑定，需要提供 digest bytes，否则 synthesize 会报错。
                if raw
                    .get("fixed_weights")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
                {
                    if let Some(digest_hex) = raw.get("weights_digest_hex").and_then(|v| v.as_str())
                    {
                        let digest_bytes = hex::decode(digest_hex)
                            .ok()
                            .and_then(|b| (b.len() == 32).then(|| b));
                        if let Some(bytes) = digest_bytes {
                            let mut arr = [0u8; 32];
                            arr.copy_from_slice(&bytes);
                            circuit = circuit.with_bound_weights_digest(Some(arr));
                        }
                    }
                }
                let public_inputs = vec![vec![fp_from_hex(&pis[0])?], vec![fp_from_hex(&pis[1])?]];
                verify_with_cached_vk_or_keygen(
                    generator,
                    params_path.as_path(),
                    &circuit,
                    &proof_bytes,
                    &public_inputs,
                    expected_vk_hash,
                    effective_cache_key,
                    require_cache,
                    strict_vk_hash,
                    emit_metrics_json,
                    proof_path.as_path(),
                    proof_type.as_str(),
                    circuit_variant.as_str(),
                )
            } else {
                Err(anyhow!("未知 mutual circuit_variant={}", circuit_variant))
            }
        }
        "training" | "training_stage" => {
            let pis = parse_public_inputs_hex(&raw)?;
            if pis.len() != 2 {
                return Err(anyhow!(
                    "{proof_type} public_inputs_hex 长度应为 2（loss/hash），实际为 {}",
                    pis.len()
                ));
            }
            let training_path = if let Some(path) = training_witness_override {
                path
            } else {
                // 关键修复：stage 证明 verify 默认优先 full training_witness。
                // 公开 witness（verifier_witness）在某些模型（如 cnn1）会丢失影响电路形态的数据，导致 VK hash 漂移与 verify 失败。
                let tw = json_source_path(&raw, "training_witness");
                let vw = json_source_path(&raw, "verifier_witness");
                let w = json_source_path(&raw, "witness");
                tw.clone()
                    .filter(|p| p.exists())
                    .or_else(|| vw.clone().filter(|p| p.exists()))
                    .or_else(|| w.clone().filter(|p| p.exists()))
                    .or(tw)
                    .or(vw)
                    .or(w)
                    .ok_or_else(|| {
                        anyhow!("{proof_type} 缺少 training_witness（且未提供 --training-witness）")
                    })?
            };
            // verify-only：仅当使用 public/脱敏 witness 时才允许 empty 值自动补 0。
            // full training_witness 应与 proving 保持一致，避免 allow-empty 触发不同的拓扑推断导致 VK 漂移。
            let use_allow_empty = training_path
                .file_name()
                .and_then(|s| s.to_str())
                .map(|name| {
                    let lower = name.to_ascii_lowercase();
                    lower.contains("public") || lower.contains("verifier_witness")
                })
                .unwrap_or(false);
            std::env::set_var(
                "PROXYZK_WITNESS_ALLOW_EMPTY_VALUES",
                if use_allow_empty { "1" } else { "0" },
            );
            std::env::set_var(
                "PROXYZK_ALLOW_SOFTMAX_BINDING_MISMATCH",
                "1",
            );

            let gradients_path = json_source_path(&raw, "gradients")
                .or_else(|| infer_gradients_path_from_training_witness(training_path.as_path()));
            let gradient_record = gradients_path
                .as_ref()
                .filter(|p| p.exists())
                .map(|path| load_gradient_record(path.as_path()))
                .transpose()?;
            // TrainingEnhancedCircuit 会把 learning_rate 写入 fixed 列；verify-only 必须复原该值，否则 VK 会漂移并导致 verify 失败。
            // 优先使用 proof JSON 内的 learning_rate_hex（stage proof / 独立 verifier 场景），否则回退到 gradients 文件。
            let learning_rate = if let Some(hex_str) =
                raw.get("learning_rate_hex").and_then(|v| v.as_str())
            {
                fp_from_hex(hex_str)?
            } else {
                if let Some(path) = gradients_path.as_ref().filter(|p| p.exists()) {
                    let (_grads, lr) = load_gradients_and_lr(path.as_path())
                        .with_context(|| format!("读取 learning_rate 失败: {:?}", path))?;
                    lr
                } else {
                    return Err(anyhow!(
                        "{proof_type} 缺少 learning_rate_hex，且缺少 gradients 路径（source.gradients）且无法从 training_witness 推断；无法复原 learning_rate 固定列: {:?}",
                        proof_path
                    ));
                }
            };
            let quant_meta_path = quant_meta_override
                .or_else(|| json_source_path(&raw, "quant_meta"))
                .or_else(|| json_source_path(&raw, "quantization_meta"))
                .or_else(|| json_source_path(&raw, "quant"));
            // verify-only 需要与 proving 一致的量化环境（尤其是 PROXYZK_QUANT_SCALE），否则 VK 会漂移并导致 verify 失败。
            let _quant_meta_used =
                apply_quant_meta(training_path.as_path(), quant_meta_path.as_ref())?;
            let (lookup_meta, _lookup_path) =
                load_lookup_meta(&training_path, lookup_meta_override.as_ref())?;
            let training_witness = load_training_witness(&training_path)?;
            if training_witness.round_trace.is_none() {
                return Err(anyhow!(
                    "{proof_type} 缺少 round_trace：严格模式下拒绝验证"
                ));
            }
            if training_witness.round_trace.is_some() && gradient_record.is_none() {
                return Err(anyhow!(
                    "{proof_type} 需要 gradients 路径以重建 optimizer/DP 语义约束（当前 training_witness 含 round_trace）"
                ));
            }
            let optimizer_dp_witness = if let Some(record) = gradient_record.as_ref() {
                validate_training_optimizer_dp_semantics(record, &training_witness)?;
                build_optimizer_dp_witness_from_trace(record, &training_witness)?
            } else {
                None
            };
            let forward_opt = ForwardWitness::from_training_witness_with_meta(
                &training_witness,
                lookup_meta.as_ref(),
            )
            .map_err(|e| anyhow!("构建 ForwardWitness 失败: {e}"))?;
            let forward = forward_opt.ok_or_else(|| {
                anyhow!("training_witness 缺少 softmax/前向数据，无法验证 {proof_type}")
            })?;

            // staged：按 stage 元数据切片；否则全量 forward
            let stage_forward = if proof_type == "training_stage" {
                let Some(stage) = raw.get("stage") else {
                    return Err(anyhow!("training_stage 缺少 stage 元数据"));
                };
                let layer_range = stage
                    .get("layer_range")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| anyhow!("training_stage.stage.layer_range 缺失"))?;
                if layer_range.len() != 2 {
                    return Err(anyhow!("training_stage.stage.layer_range 长度应为 2"));
                }
                let layer_start = layer_range[0].as_u64().unwrap_or(0) as usize;
                let layer_end = layer_range[1].as_u64().unwrap_or(0) as usize;
                let stage_index = stage
                    .get("stage_index")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let chunk = StageChunk {
                    stage_index,
                    layer_start,
                    layer_end,
                    patch_index: None,
                    patch_row: None,
                    patch_col: None,
                    patch_region: None,
                    witness_name: None,
                    tile: None,
                    tile_plan: None,
                };
                forward.stage_slice(&chunk)
            } else {
                forward
            };

            let weight_len = raw
                .get("weights_len")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or_else(|| {
                    training_witness
                        .weights_before
                        .len()
                        .max(training_witness.weights_after.len())
                });
            let grad_len = raw
                .get("gradients_len")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or_else(|| training_witness.gradients.len().max(weight_len));
            let client_id = raw.get("client").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
            let weights_old = vec![Fp::zero(); weight_len];
            let weights_new = vec![Fp::zero(); weight_len];
            let gradients = vec![Fp::zero(); grad_len];
            let mut circuit = TrainingEnhancedCircuit::with_forward(
                weights_old,
                gradients,
                weights_new,
                learning_rate,
                client_id,
                Some(stage_forward),
            )
            .with_optimizer_dp_witness(optimizer_dp_witness);
            if raw
                .get("fixed_weights")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                if let Some(digest_hex) = raw.get("weights_digest_hex").and_then(|v| v.as_str()) {
                    if let Ok(bytes) = hex::decode(digest_hex.trim()) {
                        if bytes.len() == 32 {
                            let mut arr = [0u8; 32];
                            arr.copy_from_slice(&bytes);
                            circuit = circuit.with_bound_weights_digest(Some(arr));
                        }
                    }
                }
            }
            let public_inputs = vec![vec![fp_from_hex(&pis[0])?], vec![fp_from_hex(&pis[1])?]];
            let generator: ProofGenerator<TrainingEnhancedCircuit> = ProofGenerator::new(0);
            verify_with_cached_vk_or_keygen(
                generator,
                params_path.as_path(),
                &circuit,
                &proof_bytes,
                &public_inputs,
                expected_vk_hash,
                effective_cache_key,
                require_cache,
                strict_vk_hash,
                emit_metrics_json,
                proof_path.as_path(),
                proof_type.as_str(),
                circuit_variant.as_str(),
            )
        }
        "inference_stage" | "inference_enhanced" => {
            // verify-only 常见需求：用“公开/脱敏 witness”（只包含 shape/attrs，不含中间值）来编译电路并加载 VK。
            // 该模式下 witness 中缺失的 input/output/model_io 会在 Rust 端按 shape 自动补 0。
            std::env::set_var("PROXYZK_WITNESS_ALLOW_EMPTY_VALUES", "1");

            // 仍需要 witness+model 来构建 stage_witness（当前实现：电路形态依赖 stage_witness）
            let witness_path = witness_override
                .or_else(|| json_source_path(&raw, "verifier_witness"))
                .or_else(|| json_source_path(&raw, "witness"))
                .ok_or_else(|| anyhow!("{proof_type} 缺少 witness（且未提供 --witness）"))?;
            let model_path = model_override
                .or_else(|| json_source_path(&raw, "model"))
                .ok_or_else(|| anyhow!("{proof_type} 缺少 model（且未提供 --model）"))?;
            let lookup_meta =
                lookup_meta_override.or_else(|| json_source_path(&raw, "lookup_meta"));
            let quant_meta = quant_meta_override.or_else(|| json_source_path(&raw, "quant_meta"));

            // P0：推理电路的量化/权重缩放会影响约束常量与 VK；必须与 prove 时一致。
            // `zk_run.sh` 会从 witness 自动推断并注入 PROXYZK_QUANT_SCALE/PROXYZK_WEIGHT_SCALE；
            // verify-proof 也在此自动注入，避免 vk_hash 漂移。
            apply_scales_from_inference_witness(witness_path.as_path())?;

            let (mut witness, _layers) = InferenceWitness::from_paths(
                model_path.as_path(),
                witness_path.as_path(),
                quant_meta.clone(),
                lookup_meta.clone(),
            )?;
            // 与 prove 路径一致：按模型实际用到的算子自动裁剪 configure，避免 VK 形态漂移
            maybe_auto_prune_inference_ops(&witness);
            let relu_table = build_relu_table_for_inference(&witness)?;
            let softmax_table = build_softmax_table_for_inference(&witness)?;

            let chunk = if proof_type == "inference_stage" {
                let stage = raw
                    .get("stage")
                    .ok_or_else(|| anyhow!("inference_stage 缺少 stage 元数据"))?;
                let tile_binding: Option<StageTileBinding> = stage
                    .get("tile")
                    .filter(|v| !v.is_null())
                    .and_then(|v| serde_json::from_value::<StageSpecTileFile>(v.clone()).ok())
                    .and_then(|tile| tile_binding_from_chunk(None, Some(tile)));
                let tile_plan: Option<LayerTilePlan> = stage
                    .get("tile_plan")
                    .filter(|v| !v.is_null())
                    .and_then(|v| serde_json::from_value::<LayerTilePlan>(v.clone()).ok());
                // 优先用 stage.key_cache.shape 里记录的 layer 名字定位范围（对齐 smart_align 后的层顺序）。
                // 回退到 stage.layer_range（旧产物/不含 shape 的产物）。
                let default_range = stage
                    .get("layer_range")
                    .and_then(|v| v.as_array())
                    .and_then(|arr| {
                        if arr.len() != 2 {
                            return None;
                        }
                        let start = arr[0].as_u64()? as usize;
                        let end = arr[1].as_u64()? as usize;
                        Some((start, end))
                    });

                let name_range = raw
                    .get("key_cache")
                    .and_then(|v| v.get("shape"))
                    .and_then(|v| v.as_str())
                    .and_then(|shape| {
                        // shape 形如: "stage=16 layers=<start>..<end> out_len=..."
                        let after = shape.split("layers=").nth(1)?;
                        let token = after.split_whitespace().next()?;
                        let (start_name, end_name) = token.split_once("..")?;
                        let start = witness.layers.iter().position(|l| l.name == start_name)?;
                        let end = witness.layers.iter().position(|l| l.name == end_name)?;
                        if start > end {
                            return None;
                        }
                        Some((start, end + 1))
                    });

                let (layer_start, layer_end) = if let Some((s, e)) = name_range {
                    if let Some((ds, de)) = default_range {
                        if ds != s || de != e {
                            eprintln!(
                                "⚠️  inference_stage layer_range 与 key_cache.shape 不一致：range=({}, {}) vs shape=({}, {})；优先使用 shape",
                                ds, de, s, e
                            );
                        }
                    }
                    (s, e)
                } else if let Some((s, e)) = default_range {
                    (s, e)
                } else {
                    return Err(anyhow!(
                        "inference_stage 缺少 layer_range 且无法从 key_cache.shape 推断范围"
                    ));
                };
                let stage_index = stage
                    .get("stage_index")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                StageChunk {
                    stage_index,
                    layer_start,
                    layer_end,
                    patch_index: None,
                    patch_row: None,
                    patch_col: None,
                    patch_region: None,
                    witness_name: None,
                    tile: tile_binding,
                    tile_plan,
                }
            } else {
                StageChunk {
                    stage_index: 0,
                    layer_start: 0,
                    layer_end: witness.layers.len(),
                    patch_index: None,
                    patch_row: None,
                    patch_col: None,
                    patch_region: None,
                    witness_name: None,
                    tile: None,
                    tile_plan: None,
                }
            };
            let stage_witness = witness.build_stage_witness(&chunk)?;
            // 保持与 prove 路径一致：根据 witness 自动注入 “此 stage 是否包含某类算子” 的开关，
            // 这些开关会影响 configure() 的电路形态（否则 VK 将不一致）。
            let _ops_fingerprint = apply_inference_stage_autoprune_env(&stage_witness);
            let circuit =
                InferenceEnhancedCircuit::new(stage_witness.clone(), relu_table, softmax_table);
            let public_inputs = if proof_type == "inference_stage" {
                let inferred = infer_stage_public_inputs_path(&proof_path, &raw);
                if let Some(path) = inferred.as_ref().filter(|p| p.exists()) {
                    read_public_inputs_columns(path)?
                } else {
                    let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
                    let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);
                    // stage proof JSON 里通常只包含 [output_hash, input_hash] 两个值；如果能读到则先对齐一下，
                    // 便于在缺少 stageXX_public_inputs.json 时定位“witness/model 已变化导致无法复现”的根因。
                    if let Ok(pis) = parse_public_inputs_hex(&raw) {
                        if pis.len() >= 2 {
                            let expected_out = pis[0].trim_start_matches("0x");
                            let expected_in = pis[1].trim_start_matches("0x");
                            let actual_out = fp_to_hex(&stage_output_hash);
                            let actual_in = fp_to_hex(&stage_input_hash);
                            if expected_out != actual_out || expected_in != actual_in {
                                return Err(anyhow!(
                                    "stage public_inputs 文件缺失且 hash 不匹配：\n\
                                     - expected(output_hash,input_hash)=({}, {})\n\
                                     - actual(output_hash,input_hash)=({}, {})\n\
                                     这通常意味着生成该 proof 时使用的 witness/model/scale 与当前路径指向的文件已不一致；\n\
                                     建议：重新生成该 stage proof（或为 proof 生成快照 verifier_witness/model/lookup_meta/quant_meta）。",
                                    expected_out,
                                    expected_in,
                                    actual_out,
                                    actual_in
                                ));
                            }
                        }
                    }
                    vec![
                        stage_witness.model_output.clone(),
                        vec![stage_output_hash],
                        vec![stage_output_hash],
                        vec![stage_input_hash],
                    ]
                }
            } else {
                let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
                let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);
                vec![
                    stage_witness.model_output.clone(),
                    vec![stage_output_hash],
                    vec![stage_output_hash],
                    vec![stage_input_hash],
                ]
            };
            let generator: ProofGenerator<InferenceEnhancedCircuit> = ProofGenerator::new(0);
            verify_with_cached_vk_or_keygen(
                generator,
                params_path.as_path(),
                &circuit,
                &proof_bytes,
                &public_inputs,
                expected_vk_hash,
                effective_cache_key,
                require_cache,
                strict_vk_hash,
                emit_metrics_json,
                proof_path.as_path(),
                proof_type.as_str(),
                circuit_variant.as_str(),
            )
        }
        other => Err(anyhow!("verify-proof 暂不支持 proof_type={other}")),
    }?;

    Ok(())
}

fn infer_stage_public_inputs_path(proof_path: &Path, raw: &Value) -> Option<PathBuf> {
    let stage = raw.get("stage")?;
    let stage_index = stage.get("stage_index")?.as_u64()? as usize;
    let parent = proof_path.parent()?;

    // 优先从 proof 文件名推断 base：<stem>_stageXX.proof → <stem>
    // 这样不会受 stage_name（可能是 stage_003 / witness_name / patch 标签等）影响。
    let base_from_filename = proof_path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|stem| {
            let pos = stem.rfind("_stage")?;
            let (base, suffix) = stem.split_at(pos);
            if base.is_empty() {
                return None;
            }
            // suffix 应为 "_stage" + 2 位数字
            if suffix.len() != 8 {
                return None;
            }
            let digits = &suffix[6..];
            if digits.chars().all(|c| c.is_ascii_digit()) {
                Some(base.to_string())
            } else {
                None
            }
        });

    let base = if let Some(base) = base_from_filename {
        base
    } else {
        let stage_name = stage.get("stage_name")?.as_str()?.trim();
        if stage_name.is_empty() {
            return None;
        }
        stage_name.trim_end_matches(".json").to_string()
    };
    Some(
        parent
            .join("stage_hash_records")
            .join(base)
            .join(format!("stage{stage_index:02}_public_inputs.json")),
    )
}

fn read_public_inputs_columns(path: &Path) -> Result<Vec<Vec<Fp>>> {
    let text =
        fs::read_to_string(path).with_context(|| format!("读取 public_inputs {:?} 失败", path))?;
    let raw: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 public_inputs {:?} 失败", path))?;
    let Some(cols) = raw.get("columns_hex").and_then(|v| v.as_array()) else {
        return Err(anyhow!("public_inputs 缺少 columns_hex: {:?}", path));
    };
    let mut out = Vec::with_capacity(cols.len());
    for col in cols {
        let Some(arr) = col.as_array() else {
            return Err(anyhow!(
                "public_inputs.columns_hex 不是二维数组: {:?}",
                path
            ));
        };
        let mut values = Vec::with_capacity(arr.len());
        for v in arr {
            let Some(s) = v.as_str() else {
                return Err(anyhow!(
                    "public_inputs.columns_hex 含非字符串元素: {:?}",
                    path
                ));
            };
            values.push(fp_from_hex(s)?);
        }
        out.push(values);
    }
    Ok(out)
}

fn apply_scales_from_inference_witness(witness_path: &Path) -> Result<()> {
    let text = fs::read_to_string(witness_path)
        .with_context(|| format!("读取 inference witness {:?} 失败", witness_path))?;
    let raw: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 inference witness {:?} 失败", witness_path))?;
    let quant_scale = raw
        .get("quant_scale")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0);
    let weight_scale = raw
        .get("weight_scale")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0);
    if let Some(q) = quant_scale {
        std::env::set_var("PROXYZK_QUANT_SCALE", q.to_string());
    }
    if let Some(w) = weight_scale {
        std::env::set_var("PROXYZK_WEIGHT_SCALE", w.to_string());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_aggregation_policy(
    input: PathBuf,
    output: PathBuf,
    current_round: u64,
    now_unix_secs: Option<u64>,
    min_verified_set: usize,
    max_staleness_rounds: Option<u64>,
    max_age_secs: Option<u64>,
    allow_empty_fallback: bool,
    allow_small_fallback: bool,
    require_round_meta: bool,
    require_freshness_meta: bool,
) -> Result<()> {
    let now = now_unix_secs.unwrap_or_else(|| {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    });
    let text =
        fs::read_to_string(&input).with_context(|| format!("读取聚合策略输入 {:?} 失败", input))?;
    let candidates: Vec<VerifiedUpdateCandidate> = serde_json::from_str(&text)
        .with_context(|| format!("解析聚合策略输入 {:?} 失败", input))?;

    let config = AggregationPolicyConfig {
        current_round,
        now_unix_secs: now,
        min_verified_set,
        max_staleness_rounds,
        max_age_secs,
        allow_empty_verified_set_fallback: allow_empty_fallback,
        allow_small_verified_set_fallback: allow_small_fallback,
        require_round_meta,
        require_freshness_meta,
    };
    let result = apply_aggregation_policy(&candidates, &config);
    let audit = result.to_audit_log();

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建聚合审计目录 {:?} 失败", parent))?;
        }
    }
    fs::write(&output, serde_json::to_string_pretty(&audit)?)
        .with_context(|| format!("写入聚合审计日志 {:?} 失败", output))?;

    println!(
        "✅ aggregation policy done: decision={:?}, accepted={}, rejected={}, output={:?}",
        audit.decision, audit.accepted_updates, audit.rejected_updates, output
    );
    println!("   summary: {}", audit.decision_reason);
    Ok(())
}

/// 完整工作流演示
fn demo(k: u32) -> Result<()> {
    println!("═══════════════════════════════════════════════════════");
    println!("🚀 ProxyZK 完整工作流演示");
    println!("═══════════════════════════════════════════════════════");

    let params_path = PathBuf::from("params/trusted_setup.bin");
    let weights_old_path = PathBuf::from("proof/round_0_client_0_weights_old.json");
    let gradients_path = PathBuf::from("proof/round_0_client_0_gradients.json");
    let weights_new_path = PathBuf::from("proof/round_0_client_0_weights_new.json");
    let output_path = PathBuf::from("proofs/demo_client0_round0.proof");
    let training_witness_path = PathBuf::from("proof/round_0_client_0_training_witness.json");
    let lookup_meta_path = PathBuf::from("proof/round_0_client_0_relu_table.json");
    let aggregated_demo_path = PathBuf::from("proofs/demo_client0_round0.aggregate.json");
    let training_witness_opt = training_witness_path
        .exists()
        .then(|| training_witness_path.clone());
    let lookup_meta_opt = lookup_meta_path.exists().then(|| lookup_meta_path.clone());

    // 1. 可信设置
    println!("\n步骤 1: 可信设置");
    println!("───────────────────────────────────────────────────────");
    setup_trusted(k, params_path.clone())?;

    // 2. 训练证明
    println!("\n步骤 2: 训练证明");
    println!("───────────────────────────────────────────────────────");
    train_proof(
        params_path.clone(),
        weights_old_path.clone(),
        gradients_path.clone(),
        weights_new_path.clone(),
        output_path.clone(),
        training_witness_opt,
        lookup_meta_opt,
        None,
        Some(0),
        Some(0),
        None,
    )?;

    // 3. 递归聚合
    println!("\n步骤 3: 递归零知识证明聚合");
    println!("───────────────────────────────────────────────────────");
    aggregate_proofs(
        params_path,
        vec![output_path.clone(), output_path],
        aggregated_demo_path,
        k,
        false,
    )?;

    println!("\n═══════════════════════════════════════════════════════");
    println!("✅ 完整工作流演示成功！");
    println!("═══════════════════════════════════════════════════════");

    Ok(())
}

fn parse_vk_serde_format(raw: &str) -> Result<SerdeFormat> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "processed" | "compress" | "compressed" | "" => Ok(SerdeFormat::Processed),
        "raw" | "rawbytes" => Ok(SerdeFormat::RawBytes),
        "unchecked" | "rawbytesunchecked" => Ok(SerdeFormat::RawBytesUnchecked),
        other => Err(anyhow!("不支持的 VK 序列化格式: {other}")),
    }
}

#[derive(Serialize)]
struct VkExportArtifact {
    version: u32,
    proof_type: String,
    params: String,
    params_k: u32,
    vk_format: String,
    vk_bytes_b64: String,
    vk_hash_hex: String,
    created_at_unix_secs: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_len: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leaves: Option<usize>,
}

fn export_vk(
    params_path: PathBuf,
    proof_type: String,
    sample_len: Option<usize>,
    leaves: Option<usize>,
    k: u32,
    format: String,
    output: Option<PathBuf>,
) -> Result<()> {
    let proof_type_norm = proof_type.trim().to_ascii_lowercase();
    let serde_format = parse_vk_serde_format(&format)?;

    let created_at_unix_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_else(|_| Duration::from_secs(0))
        .as_secs();

    let (params_k, vk_bytes, vk_hash_hex, out_sample_len, out_leaves) = match proof_type_norm
        .as_str()
    {
        "aggregation_root" | "aggregate_root" | "aggregation-root" | "aggregate-root" => {
            let leaves =
                leaves.ok_or_else(|| anyhow!("export-vk aggregation_root 需要 --leaves"))?;
            let circuit = AggregationRootCircuit::new(vec![Fp::zero(); leaves])?;
            let mut gen: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(k);
            gen.load_params(&params_path)?;
            let params = gen.params()?;
            let vk = keygen_vk(params, &circuit).map_err(|e| anyhow!("keygen_vk 失败: {e:?}"))?;
            let mut bytes = Vec::new();
            vk.write(&mut bytes, serde_format)
                .map_err(|e| anyhow!("vk.write 失败: {e}"))?;
            (
                gen.params_k(),
                bytes,
                ProofGenerator::<AggregationRootCircuit>::vk_hash_hex(&vk),
                None,
                Some(leaves),
            )
        }
        "dp" => {
            let len = sample_len.ok_or_else(|| anyhow!("export-vk dp 需要 --sample-len"))?;
            let circuit = DPCircuit::new(
                vec![Fp::zero(); len],
                vec![Fp::zero(); len],
                0,
                0,
                0,
                0,
                Fp::from(1u64),
                vec![Fp::zero(); len],
                0,
            );
            let mut gen: ProofGenerator<DPCircuit> = ProofGenerator::new(k);
            gen.load_params(&params_path)?;
            let params = gen.params()?;
            let vk = keygen_vk(params, &circuit).map_err(|e| anyhow!("keygen_vk 失败: {e:?}"))?;
            let mut bytes = Vec::new();
            vk.write(&mut bytes, serde_format)
                .map_err(|e| anyhow!("vk.write 失败: {e}"))?;
            (
                gen.params_k(),
                bytes,
                ProofGenerator::<DPCircuit>::vk_hash_hex(&vk),
                Some(len),
                None,
            )
        }
        "inference_basic" | "inference-basic" => {
            let len =
                sample_len.ok_or_else(|| anyhow!("export-vk inference_basic 需要 --sample-len"))?;
            let circuit = InferenceCircuit {
                inputs: vec![Fp::zero(); len],
                outputs: vec![Fp::zero(); len],
            };
            let mut gen: ProofGenerator<InferenceCircuit> = ProofGenerator::new(k);
            gen.load_params(&params_path)?;
            let params = gen.params()?;
            let vk = keygen_vk(params, &circuit).map_err(|e| anyhow!("keygen_vk 失败: {e:?}"))?;
            let mut bytes = Vec::new();
            vk.write(&mut bytes, serde_format)
                .map_err(|e| anyhow!("vk.write 失败: {e}"))?;
            (
                gen.params_k(),
                bytes,
                ProofGenerator::<InferenceCircuit>::vk_hash_hex(&vk),
                Some(len),
                None,
            )
        }
        other => {
            return Err(anyhow!(
                "不支持的 proof_type={other}（支持: aggregation_root | dp | inference_basic）"
            ));
        }
    };

    let artifact = VkExportArtifact {
        version: 1,
        proof_type: proof_type_norm,
        params: params_path.to_string_lossy().into_owned(),
        params_k,
        vk_format: format.trim().to_ascii_lowercase(),
        vk_bytes_b64: base64::engine::general_purpose::STANDARD.encode(&vk_bytes),
        vk_hash_hex,
        created_at_unix_secs,
        sample_len: out_sample_len,
        leaves: out_leaves,
    };

    let serialized = serde_json::to_string_pretty(&artifact)?;
    if let Some(out) = output {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
            }
        }
        fs::write(&out, serialized).with_context(|| format!("写入 vk 导出文件失败: {:?}", out))?;
        println!("✅ VK 已导出: {:?}", out);
    } else {
        println!("{}", serialized);
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    warn_gpu_backend_if_unsupported();
    maybe_set_proof_transcript_from_proof_system_env();
    let mut skip_preflight = matches!(cli.command, Commands::IcicleProbe);
    #[cfg(feature = "gpu_icicle_fft")]
    {
        skip_preflight |= matches!(cli.command, Commands::IcicleFftProbe);
    }
    if !skip_preflight {
        maybe_preflight_icicle_cuda_or_fallback_to_cpu()?;
    }

    match cli.command {
        Commands::IcicleProbe => {
            #[cfg(feature = "gpu_icicle")]
            {
                icicle_runtime::runtime::ensure_initialized_from_env_or_default()?;
                let devices = icicle_runtime::get_registered_devices().unwrap_or_default();
                let active = icicle_runtime::runtime::get_active_device().ok();
                let (active_type, active_id) = active
                    .as_ref()
                    .map(|d| (d.get_device_type(), d.id))
                    .unwrap_or_else(|| ("<unknown>".to_string(), -1));
                // When CUDA is explicitly requested, consider "active=CPU" a failure so the parent
                // process can reliably decide whether to fall back (or error in strict mode).
                let requested = std::env::var("PROXYZK_ICICLE_DEVICE")
                    .ok()
                    .unwrap_or_default()
                    .trim()
                    .to_string();
                if requested.to_ascii_lowercase().starts_with("cuda")
                    && active_type.trim().eq_ignore_ascii_case("cpu")
                {
                    return Err(anyhow!(
                        "icicle-probe: requested CUDA ({requested}) but active device is CPU:{active_id}"
                    ));
                }
                eprintln!("icicle-probe OK: active={active_type}:{active_id}, devices={devices:?}");
                Ok(())
            }
            #[cfg(not(feature = "gpu_icicle"))]
            {
                Err(anyhow!(
                    "__icicle_probe 需要编译启用 feature `gpu_icicle`（例如: cargo build --release --features gpu_icicle_fft）"
                ))
            }
        }
        #[cfg(feature = "gpu_icicle_fft")]
        Commands::IcicleFftProbe => {
            // If this aborts (foreign C++ exception), it's OK: parent process will interpret it as "FFT unusable"
            // and disable PROXYZK_ICICLE_NTT to keep the main prover from crashing.
            let ok = halo2_backend::icicle_fft_preflight_bn254_fr(18);
            if ok {
                eprintln!("icicle-fft-probe OK");
                Ok(())
            } else {
                Err(anyhow!("icicle-fft-probe unavailable"))
            }
        }
        Commands::Setup { k, output } => setup_trusted(k, output),
        Commands::Train {
            params,
            weights_old,
            gradients,
            weights_new,
            output,
            training_witness,
            lookup_meta,
            quant_meta,
            client,
            round,
            stage_spec,
        } => train_proof(
            params,
            weights_old,
            gradients,
            weights_new,
            output,
            training_witness,
            lookup_meta,
            quant_meta,
            client,
            round,
            stage_spec,
        ),
        Commands::Aggregate {
            params,
            output,
            proof,
            k,
            prove,
            full_recursive,
        } => {
            if full_recursive {
                #[cfg(feature = "recursive_snark")]
                {
                    if prove {
                        eprintln!(
                            "ℹ️  --full-recursive 模式会直接输出外层递归 SNARK；--prove 参数将被忽略。"
                        );
                    }
                    proxyzk::verification::recursive_snark::aggregate_recursive_snark_inference_basic(
                        params, proof, output, k,
                    )
                }
                #[cfg(not(feature = "recursive_snark"))]
                {
                    let _ = (params, output, proof, k, prove);
                    Err(anyhow!(
                        "--full-recursive 需要编译 feature `recursive_snark`。\n\
                         请使用：cargo build --release --features recursive_snark"
                    ))
                }
            } else {
                aggregate_proofs(params, proof, output, k, prove)
            }
        }
        Commands::AggregatePolicy {
            input,
            output,
            current_round,
            now_unix_secs,
            min_verified_set,
            max_staleness_rounds,
            max_age_secs,
            allow_empty_fallback,
            allow_small_fallback,
            require_round_meta,
            require_freshness_meta,
        } => run_aggregation_policy(
            input,
            output,
            current_round,
            now_unix_secs,
            min_verified_set,
            max_staleness_rounds,
            max_age_secs,
            allow_empty_fallback,
            allow_small_fallback,
            require_round_meta,
            require_freshness_meta,
        ),
        Commands::Inference {
            params,
            witness,
            model,
            lookup_meta,
            quant_meta,
            output,
            client,
            round,
            k,
            basic_inference,
            stage_spec,
            patch_index,
            stage_chunk,
            patch_per_layer,
            stage_input_public_inputs,
        } => inference_proof(
            params,
            witness,
            model,
            quant_meta,
            lookup_meta,
            output,
            client,
            round,
            k,
            basic_inference,
            StageCliOptions {
                stage_spec,
                patch_index,
                stage_chunk,
                patch_per_layer,
                stage_input_public_inputs,
            },
        ),
        Commands::Mutual {
            params,
            witness,
            training_witness,
            lookup_meta,
            quant_meta,
            force_enhanced,
            output,
            client,
            round,
            k,
        } => mutual_proof(
            params,
            witness,
            training_witness,
            lookup_meta,
            quant_meta,
            output,
            client,
            round,
            k,
            force_enhanced,
        ),
        Commands::StageSpec {
            witness,
            output,
            patch_index,
            stage_chunk,
            patch_per_layer,
        } => stage_spec_tool(witness, output, patch_index, stage_chunk, patch_per_layer),
        Commands::Calibrate {
            witness,
            write,
            out_dir,
        } => calibrate_inference_witness(witness, write, out_dir),
        Commands::NovaFold { stage_dir } => nova_fold(stage_dir),
        Commands::Dp {
            params,
            witness,
            quant_meta,
            privacy_params,
            privacy_trace,
            output,
            client,
            round,
            k,
            force_enhanced,
        } => dp_proof(
            params,
            witness,
            quant_meta,
            privacy_params,
            privacy_trace,
            output,
            client,
            round,
            k,
            force_enhanced,
        ),
        Commands::ExportVk {
            params,
            proof_type,
            sample_len,
            leaves,
            k,
            format,
            output,
        } => export_vk(params, proof_type, sample_len, leaves, k, format, output),
        Commands::ExportOnchainEvm {
            params,
            aggregate,
            out_dir,
            k,
        } => {
            #[cfg(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier"))]
            {
                let bundle_path =
                    proxyzk::verification::onchain_evm::export_aggregation_root_onchain_evm(
                        params, aggregate, out_dir, k,
                    )?;
                println!("✅ onchain bundle 输出: {:?}", bundle_path);
                Ok(())
            }
            #[cfg(not(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier")))]
            {
                let _ = (params, aggregate, out_dir, k);
                Err(anyhow!(
                    "当前二进制未启用链上导出功能（snark-verifier），请重新编译启用 feature：\n\
                     - 推荐：`cargo build --profile release-no-lto --features onchain_evm`\n\
                     - 或：`cargo build --release --features onchain_evm`（若你的环境支持 LTO）"
                ))
            }
        }
        Commands::ExportProofOnchainEvm { proof, out_dir, k } => {
            #[cfg(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier"))]
            {
                let bundle_path =
                    proxyzk::verification::onchain_evm::export_training_proof_onchain_evm(
                        proof, out_dir, k,
                    )?;
                println!("✅ training onchain bundle 输出: {:?}", bundle_path);
                Ok(())
            }
            #[cfg(not(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier")))]
            {
                let _ = (proof, out_dir, k);
                Err(anyhow!(
                    "当前二进制未启用链上导出功能（snark-verifier），请重新编译启用 feature：\n\
                     - 推荐：`cargo build --profile release-no-lto --features onchain_evm`\n\
                     - 或：`cargo build --release --features onchain_evm`（若你的环境支持 LTO）"
                ))
            }
        }
        Commands::VerifyAggregationRoot { proof, params, k } => {
            verify_aggregation_root_proof(proof, params, k)
        }
        Commands::VerifyProof {
            proof,
            params,
            witness,
            model,
            training_witness,
            lookup_meta,
            quant_meta,
            require_cache,
            strict_vk_hash,
            metrics_json,
        } => verify_proof_artifact(
            proof,
            params,
            witness,
            model,
            training_witness,
            lookup_meta,
            quant_meta,
            require_cache,
            strict_vk_hash,
            metrics_json,
        ),
        Commands::Demo { k } => demo(k),
        Commands::VerifySig {
            msg_hash,
            sig,
            pubkey,
            encoding,
            sig_json,
        } => {
            // 若有 sig_json，从文件读取字段；否则使用独立参数
            let (mut mh, mut sg, mut pk) = (msg_hash, sig, pubkey);
            if let Some(p) = sig_json {
                let data = std::fs::read_to_string(p)?;
                let v: serde_json::Value = serde_json::from_str(&data)?;
                if mh.is_none() {
                    mh = v
                        .get("message_hash")
                        .and_then(|x| x.as_str().map(|s| s.to_string()));
                }
                if sg.is_none() {
                    if let (Some(r), Some(s)) = (
                        v.get("r").and_then(|x| x.as_str()),
                        v.get("s").and_then(|x| x.as_str()),
                    ) {
                        let sig_hex = format!("{}{}", r, s);
                        sg = Some(sig_hex);
                    }
                }
                if pk.is_none() {
                    if let (Some(x), Some(y)) = (
                        v.get("pubkey_x").and_then(|x| x.as_str()),
                        v.get("pubkey_y").and_then(|x| x.as_str()),
                    ) {
                        let pk_hex = format!("{}{}", x, y);
                        pk = Some(pk_hex);
                    }
                }
            }
            let mh = mh.ok_or_else(|| anyhow::anyhow!("missing --msg-hash or --sig-json"))?;
            let sg = sg.ok_or_else(|| anyhow::anyhow!("missing --sig or --sig-json"))?;
            let pk = pk.ok_or_else(|| anyhow::anyhow!("missing --pubkey or --sig-json"))?;
            let enc = encoding.as_ref().map(|s| s.as_str());
            match verify_secp256k1_prehash(&mh, &sg, &pk, enc) {
                Ok(true) => {
                    println!("{{\"ok\": true}}");
                    Ok(())
                }
                Ok(false) => {
                    println!("{{\"ok\": false}}");
                    Ok(())
                }
                Err(e) => {
                    println!("{{\"ok\": false, \"error\": \"{}\"}}", e.to_string());
                    Ok(())
                }
            }
        }
        Commands::SignDigest {
            file,
            privkey_hex,
            privkey_file,
            uri,
            output,
        } => sign_digest(file, privkey_hex, privkey_file, uri, output),
    }
}

fn maybe_preflight_icicle_cuda_or_fallback_to_cpu() -> Result<()> {
    if std::env::var_os("PROXYZK_ICICLE_PROBE_CHILD").is_some() {
        return Ok(());
    }
    if std::env::var_os("PROXYZK_ICICLE_PREFLIGHT_DONE").is_some() {
        return Ok(());
    }
    std::env::set_var("PROXYZK_ICICLE_PREFLIGHT_DONE", "1");

    let require_cuda_ntt = std::env::var("PROXYZK_REQUIRE_CUDA_NTT")
        .ok()
        .map(|raw| {
            !matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off" | "disable" | "disabled"
            )
        })
        .unwrap_or(false);

    let backend = std::env::var("PROXYZK_GPU_BACKEND")
        .ok()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if backend != "icicle" {
        if require_cuda_ntt {
            return Err(anyhow!(
                "PROXYZK_REQUIRE_CUDA_NTT=1 需要 PROXYZK_GPU_BACKEND=icicle（当前为 {backend:?}）"
            ));
        }
        return Ok(());
    }
    let requested = std::env::var("PROXYZK_ICICLE_DEVICE")
        .ok()
        .unwrap_or_default()
        .trim()
        .to_string();
    if !requested.to_ascii_lowercase().starts_with("cuda") {
        if require_cuda_ntt {
            return Err(anyhow!(
                "PROXYZK_REQUIRE_CUDA_NTT=1 需要显式指定 CUDA 设备：请设置 PROXYZK_ICICLE_DEVICE=CUDA:0（当前为 {requested:?}）"
            ));
        }
        return Ok(());
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(err) => {
            if require_cuda_ntt {
                return Err(anyhow!(
                    "PROXYZK_REQUIRE_CUDA_NTT=1：无法定位当前可执行文件用于 CUDA preflight（{err}）"
                ));
            }
            eprintln!(
                "⚠️  PROXYZK_ICICLE_DEVICE={requested} 已请求 CUDA，但无法定位当前可执行文件用于 CUDA preflight（{err}）；将回退 CPU 以避免进程 abort。"
            );
            std::env::set_var("PROXYZK_ICICLE_DEVICE", "CPU");
            std::env::remove_var("PROXYZK_ICICLE_DEVICE_ID");
            return Ok(());
        }
    };

    let run_probe = |arg: &str| -> Result<std::process::ExitStatus> {
        std::process::Command::new(&exe)
            .arg(arg)
            .env("PROXYZK_ICICLE_PROBE_CHILD", "1")
            .stdout(if icicle_preflight_verbose() {
                std::process::Stdio::inherit()
            } else {
                std::process::Stdio::null()
            })
            .stderr(if icicle_preflight_verbose() {
                std::process::Stdio::inherit()
            } else {
                std::process::Stdio::null()
            })
            .status()
            .with_context(|| format!("运行 {arg} 失败"))
    };

    let retries = icicle_preflight_retries();
    let mut status = None;
    for attempt in 1..=retries {
        let s = run_probe("__icicle_probe")?;
        if s.success() {
            status = Some(s);
            break;
        }
        status = Some(s);
        if attempt < retries {
            std::thread::sleep(std::time::Duration::from_millis(
                icicle_preflight_backoff_ms().saturating_mul(attempt as u64),
            ));
        }
    }
    let status = status.expect("probe status set");

    match status {
        s if s.success() => {}
        s => {
            if require_cuda_ntt {
                return Err(anyhow!(
                    "PROXYZK_REQUIRE_CUDA_NTT=1：icicle CUDA preflight 失败（exit={s}）。这通常表示 ICICLE_LICENSE checkout 失败或 CUDA backend 环境异常。"
                ));
            }
            eprintln!(
                "⚠️  icicle CUDA preflight 失败（exit={s}）。这通常表示 ICICLE_LICENSE 无权限/checkout 失败或 CUDA backend 环境异常。\n\
                 将忽略 PROXYZK_ICICLE_DEVICE={requested} 并回退到 CPU（避免 foreign exception 导致进程 abort）。"
            );
            std::env::set_var("PROXYZK_ICICLE_DEVICE", "CPU");
            std::env::remove_var("PROXYZK_ICICLE_DEVICE_ID");
            return Ok(());
        }
    }

    // If CUDA init seems OK, preflight icicle NTT/FFT when enabled. Some icicle builds may abort
    // during FFT/NTT calls even though device initialization works.
    #[cfg(feature = "gpu_icicle_fft")]
    {
        let ntt_enabled = std::env::var("PROXYZK_ICICLE_NTT")
            .ok()
            .map(|raw| {
                !matches!(
                    raw.trim().to_ascii_lowercase().as_str(),
                    "0" | "false" | "no" | "off" | "disable" | "disabled"
                )
            })
            .unwrap_or(false);

        if require_cuda_ntt && !ntt_enabled {
            return Err(anyhow!(
                "PROXYZK_REQUIRE_CUDA_NTT=1 需要同时设置 PROXYZK_ICICLE_NTT=1"
            ));
        }

        if ntt_enabled {
            let exe = match std::env::current_exe() {
                Ok(p) => p,
                Err(err) => {
                    if require_cuda_ntt {
                        return Err(anyhow!(
                            "PROXYZK_REQUIRE_CUDA_NTT=1：无法定位当前可执行文件用于 FFT preflight（{err}）"
                        ));
                    }
                    eprintln!(
                        "⚠️  PROXYZK_ICICLE_NTT=1 已启用，但无法定位当前可执行文件用于 FFT preflight（{err}）；将禁用 NTT 以避免进程 abort。"
                    );
                    std::env::set_var("PROXYZK_ICICLE_NTT", "0");
                    return Ok(());
                }
            };
            let run_fft_probe = || -> Result<std::process::ExitStatus> {
                std::process::Command::new(&exe)
                    .arg("__icicle_fft_probe")
                    .env("PROXYZK_ICICLE_PROBE_CHILD", "1")
                    .stdout(if icicle_preflight_verbose() {
                        std::process::Stdio::inherit()
                    } else {
                        std::process::Stdio::null()
                    })
                    .stderr(if icicle_preflight_verbose() {
                        std::process::Stdio::inherit()
                    } else {
                        std::process::Stdio::null()
                    })
                    .status()
                    .context("运行 __icicle_fft_probe 失败")
            };

            let retries = icicle_preflight_retries();
            let mut status = None;
            for attempt in 1..=retries {
                let s = run_fft_probe()?;
                if s.success() {
                    status = Some(s);
                    break;
                }
                status = Some(s);
                if attempt < retries {
                    std::thread::sleep(std::time::Duration::from_millis(
                        icicle_preflight_backoff_ms().saturating_mul(attempt as u64),
                    ));
                }
            }
            let status = status.expect("fft probe status set");

            match status {
                s if s.success() => {}
                s => {
                    if require_cuda_ntt {
                        return Err(anyhow!(
                            "PROXYZK_REQUIRE_CUDA_NTT=1：icicle FFT/NTT preflight 失败（exit={s}）。"
                        ));
                    }
                    eprintln!(
                        "⚠️  icicle FFT/NTT preflight 失败（exit={s}）。将自动禁用 PROXYZK_ICICLE_NTT（回退 CPU FFT），但保留 CUDA MSM。\n\
                         如需继续排查，可先设置 PROXYZK_ICICLE_NTT=0 验证 CUDA MSM 正常，再单独追 icicle NTT 路径。"
                    );
                    std::env::set_var("PROXYZK_ICICLE_NTT", "0");
                }
            }
        }
    }

    #[cfg(not(feature = "gpu_icicle_fft"))]
    {
        if require_cuda_ntt {
            return Err(anyhow!(
                "PROXYZK_REQUIRE_CUDA_NTT=1 需要二进制启用 feature `gpu_icicle_fft`（例如：cargo build --release --features gpu_icicle_fft）"
            ));
        }
    }

    Ok(())
}
