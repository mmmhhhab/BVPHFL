//! 递归聚合（纯 Halo2 实现）
//!
//! 说明：
//! - 读取 leaf 证明（JSON）中的 `proof_hex` 与 `public_inputs_hex`，
//!   计算叶子承诺 `commitment = Poseidon(Hash(proof)||Hash(inputs)||Hash(meta))`。
//! - 父节点使用标准 Poseidon 参数；电路内通过 `PoseidonHashOneConfig` 逐轮约束哈希。
//! - 递归构建二叉树，输出聚合 JSON（可重放验证）。

use crate::{
    circuits::proofs::{
        dp::{
            dp_prf_trace_from_seed, DPCircuit, DP_PRF_ALPHA, DP_PRF_BETA, DP_PRF_MODULUS,
            DP_PRF_SHIFT,
        },
        inference::InferenceCircuit,
        inference_enhanced::{poseidon_hash_outputs, InferenceEnhancedCircuit},
        mutual_learning::MutualLearningCircuit,
        prover::{ProofGenerator, ProofTranscript},
        training_enhanced::{
            build_optimizer_dp_witness_from_trace, ForwardWitness, TrainingEnhancedCircuit,
        },
    },
    utils::{
        fixed_weights::{fixed_weights_binding_mode, FixedWeightsBindingMode},
        inference_witness::{InferenceWitness, StageChunk},
        json_utils::{
            f64_to_fp, json_value_to_f64, load_gradient_record_from_file, read_f64_array,
            read_fp_array, read_json_file, GradientFileRecord,
        },
        lookup::{RangeSpec, ReluTable, SoftmaxTable},
        poseidon_gadget::PoseidonHashOneConfig,
        poseidon_native::{poseidon_hash_one_compatible, poseidon_hash_with_domain},
        poseidon_params::PoseidonDomain,
        witness::{LookupTableMeta, TrainingWitness},
    },
};
use anyhow::{anyhow, Context, Result};
use halo2_proofs::arithmetic::Field;
use halo2_proofs::dev::MockProver;
use halo2curves::bn256::Fr as Fp;
use halo2curves::ff::PrimeField;
use log::warn;
use once_cell::sync::Lazy;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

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

    fn unset(key: &'static str) -> Self {
        let prev = std::env::var(key).ok();
        std::env::remove_var(key);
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

fn canonicalize_cache_path(path: &Path) -> String {
    std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .into_owned()
}

fn build_key_cache_key(
    params_path: &Path,
    params_k: u32,
    circuit_variant: &str,
    shape: &str,
    fixed_weights: bool,
    weights_digest_hex: Option<&str>,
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
    }
    hex::encode(hasher.finalize())
}

fn digest_fp_values_hex<'a>(values: impl Iterator<Item = &'a Fp>) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_repr().as_ref());
    }
    hex::encode(hasher.finalize())
}

fn int_to_fp_signed(value: i64) -> Fp {
    if value >= 0 {
        Fp::from(value as u64)
    } else {
        -Fp::from((-value) as u64)
    }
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

fn digest_fp_vector_poseidon_hex(domain: PoseidonDomain, values: &[Fp]) -> String {
    fp_to_hex(&poseidon_hash_with_domain(domain, values))
}

pub fn verify_training_round_trace_binding(
    training_witness: &TrainingWitness,
    weights_before: &[Fp],
    gradients: &[Fp],
    weights_after: &[Fp],
) -> Result<()> {
    let Some(trace) = training_witness.round_trace.as_ref() else {
        return Ok(());
    };
    if trace.steps.is_empty() {
        return Err(anyhow!("round_trace.steps 为空，无法绑定训练步骤语义"));
    }

    let before_digest_hex =
        digest_fp_vector_poseidon_hex(PoseidonDomain::WitnessHash, weights_before);
    let after_digest_hex =
        digest_fp_vector_poseidon_hex(PoseidonDomain::WitnessHash, weights_after);
    let gradients_digest_hex =
        digest_fp_vector_poseidon_hex(PoseidonDomain::WitnessHash, gradients);

    let mut expected_prev = before_digest_hex.clone();
    let mut prev_momentum_digest: Option<String> = None;
    let mut prev_variance_digest: Option<String> = None;
    let mut eps_acc = 0.0_f64;
    let mut delta_acc = 0.0_f64;
    let mut commitments = Vec::<Fp>::with_capacity(trace.steps.len());

    for (idx, step) in trace.steps.iter().enumerate() {
        if step.step_idx != idx as u64 {
            return Err(anyhow!(
                "round_trace step_idx 非连续: idx={} step_idx={}",
                idx,
                step.step_idx
            ));
        }
        if !step.weights_before_digest_hex.is_empty()
            && !step
                .weights_before_digest_hex
                .eq_ignore_ascii_case(&expected_prev)
        {
            return Err(anyhow!(
                "round_trace steps[{idx}] weights_before_digest_hex 不匹配: expected={} actual={}",
                expected_prev,
                step.weights_before_digest_hex
            ));
        }
        if step.weights_after_digest_hex.is_empty() {
            return Err(anyhow!(
                "round_trace steps[{idx}] 缺少 weights_after_digest_hex"
            ));
        }

        if let Some(kind_raw) = step.optimizer_kind.as_deref() {
            let kind = kind_raw.trim().to_ascii_lowercase();
            if !kind.is_empty() {
                match kind.as_str() {
                    "sgd" => {}
                    "momentum" | "adam" => {
                        let prev = step
                            .momentum_prev_digest_hex
                            .as_deref()
                            .map(str::trim)
                            .filter(|v| !v.is_empty())
                            .ok_or_else(|| {
                                anyhow!(
                                    "round_trace steps[{idx}] optimizer={kind} 缺少 momentum_prev_digest_hex"
                                )
                            })?;
                        let next = step
                            .momentum_next_digest_hex
                            .as_deref()
                            .map(str::trim)
                            .filter(|v| !v.is_empty())
                            .ok_or_else(|| {
                                anyhow!(
                                    "round_trace steps[{idx}] optimizer={kind} 缺少 momentum_next_digest_hex"
                                )
                            })?;
                        if let Some(expected_prev) = prev_momentum_digest.as_deref() {
                            if !prev.eq_ignore_ascii_case(expected_prev) {
                                return Err(anyhow!(
                                    "round_trace steps[{idx}] momentum_prev_digest_hex 与前一步不连续"
                                ));
                            }
                        }
                        prev_momentum_digest = Some(next.to_string());
                    }
                    other => {
                        return Err(anyhow!(
                            "round_trace steps[{idx}] 含不支持的 optimizer_kind={other}"
                        ));
                    }
                }

                if kind == "adam" {
                    let prev_v = step
                        .variance_prev_digest_hex
                        .as_deref()
                        .map(str::trim)
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| {
                            anyhow!(
                                "round_trace steps[{idx}] optimizer=adam 缺少 variance_prev_digest_hex"
                            )
                        })?;
                    let next_v = step
                        .variance_next_digest_hex
                        .as_deref()
                        .map(str::trim)
                        .filter(|v| !v.is_empty())
                        .ok_or_else(|| {
                            anyhow!(
                                "round_trace steps[{idx}] optimizer=adam 缺少 variance_next_digest_hex"
                            )
                        })?;
                    if let Some(expected_prev) = prev_variance_digest.as_deref() {
                        if !prev_v.eq_ignore_ascii_case(expected_prev) {
                            return Err(anyhow!(
                                "round_trace steps[{idx}] variance_prev_digest_hex 与前一步不连续"
                            ));
                        }
                    }
                    prev_variance_digest = Some(next_v.to_string());
                }
            }
        }

        if let Some(grad_norm) = step.grad_norm {
            let clipped = step.clipped_grad_norm.unwrap_or(grad_norm);
            if clipped > grad_norm + 1e-9 {
                return Err(anyhow!(
                    "round_trace steps[{idx}] clipped_grad_norm 不应大于 grad_norm: {} > {}",
                    clipped,
                    grad_norm
                ));
            }
            if let Some(bound) = step.clip_bound {
                if clipped > bound + 1e-9 {
                    return Err(anyhow!(
                        "round_trace steps[{idx}] clipped_grad_norm 超过 clip_bound: {} > {}",
                        clipped,
                        bound
                    ));
                }
            }
        }

        if let (Some(clipped), Some(noise), Some(noisy)) = (
            step.clipped_grad_norm,
            step.noise_norm,
            step.noisy_grad_norm,
        ) {
            let expected = clipped + noise;
            if (noisy - expected).abs() > 1e-6 {
                return Err(anyhow!(
                    "round_trace steps[{idx}] noisy_grad_norm 不匹配: noisy={} expected={}",
                    noisy,
                    expected
                ));
            }
        }

        if let Some(eps_step) = step.epsilon_step {
            if eps_step < -1e-12 {
                return Err(anyhow!(
                    "round_trace steps[{idx}] epsilon_step 不能为负: {}",
                    eps_step
                ));
            }
            eps_acc += eps_step;
            if let Some(expected) = step.epsilon_accum {
                if (expected - eps_acc).abs() > 1e-6 {
                    return Err(anyhow!(
                        "round_trace steps[{idx}] epsilon_accum 不匹配: expected={} actual={}",
                        expected,
                        eps_acc
                    ));
                }
            }
        }
        if let Some(delta_step) = step.delta_step {
            if delta_step < -1e-12 {
                return Err(anyhow!(
                    "round_trace steps[{idx}] delta_step 不能为负: {}",
                    delta_step
                ));
            }
            delta_acc += delta_step;
            if let Some(expected) = step.delta_accum {
                if (expected - delta_acc).abs() > 1e-6 {
                    return Err(anyhow!(
                        "round_trace steps[{idx}] delta_accum 不匹配: expected={} actual={}",
                        expected,
                        delta_acc
                    ));
                }
            }
        }

        if trace.steps.len() == 1
            && !step.gradients_digest_hex.is_empty()
            && !step
                .gradients_digest_hex
                .eq_ignore_ascii_case(&gradients_digest_hex)
        {
            return Err(anyhow!(
                "round_trace gradients_digest_hex 不匹配: expected={} actual={}",
                gradients_digest_hex,
                step.gradients_digest_hex
            ));
        }

        let batch_id = step.batch.as_ref().map(|b| b.batch_id).unwrap_or_default();
        let before_fp = fp_from_hex(step.weights_before_digest_hex.as_str())?;
        let after_fp = fp_from_hex(step.weights_after_digest_hex.as_str())?;
        let grad_fp = if step.gradients_digest_hex.is_empty() {
            Fp::zero()
        } else {
            fp_from_hex(step.gradients_digest_hex.as_str())?
        };
        let optimizer_fp = if let Some(raw) = &step.optimizer_state_digest_hex {
            if raw.is_empty() {
                Fp::zero()
            } else {
                fp_from_hex(raw)?
            }
        } else {
            Fp::zero()
        };

        let commitment = poseidon_hash_with_domain(
            PoseidonDomain::TrainingStepHash,
            &[
                Fp::from(step.step_idx),
                Fp::from(batch_id),
                before_fp,
                grad_fp,
                optimizer_fp,
                after_fp,
            ],
        );
        if let Some(expected_hex) = &step.transition_commitment_hex {
            if !expected_hex.is_empty() {
                let expected_fp = fp_from_hex(expected_hex)?;
                if expected_fp != commitment {
                    return Err(anyhow!(
                        "round_trace steps[{idx}] transition_commitment_hex 不匹配"
                    ));
                }
            }
        }
        commitments.push(commitment);
        expected_prev = step.weights_after_digest_hex.clone();
    }

    if !expected_prev.eq_ignore_ascii_case(&after_digest_hex) {
        return Err(anyhow!(
            "round_trace 最终 weights_after_digest_hex 与权重文件不一致: expected={} actual={}",
            after_digest_hex,
            expected_prev
        ));
    }

    if let Some(root_hex) = &trace.root_commitment_hex {
        if !root_hex.is_empty() {
            let expected_root = fp_from_hex(root_hex)?;
            let actual_root =
                poseidon_hash_with_domain(PoseidonDomain::TrainingRoundHash, &commitments);
            if expected_root != actual_root {
                return Err(anyhow!("round_trace root_commitment_hex 不匹配"));
            }
        }
    }

    if let Some(expected_total) = trace.epsilon_total {
        if (expected_total - eps_acc).abs() > 1e-6 {
            return Err(anyhow!(
                "round_trace epsilon_total 不匹配: expected={} actual={}",
                expected_total,
                eps_acc
            ));
        }
    }
    if let Some(expected_total) = trace.delta_total {
        if (expected_total - delta_acc).abs() > 1e-6 {
            return Err(anyhow!(
                "round_trace delta_total 不匹配: expected={} actual={}",
                expected_total,
                delta_acc
            ));
        }
    }
    Ok(())
}

pub fn validate_training_optimizer_dp_semantics(
    gradient_record: &GradientFileRecord,
    training_witness: &TrainingWitness,
) -> Result<()> {
    let optimizer = gradient_record
        .optimizer
        .as_deref()
        .unwrap_or("sgd")
        .trim()
        .to_ascii_lowercase();
    match optimizer.as_str() {
        "sgd" | "momentum" | "adam" => {}
        other => {
            return Err(anyhow!(
                "training_enhanced 暂不支持 optimizer={other}（当前支持: sgd/momentum/adam）"
            ));
        }
    }

    let trace = training_witness.round_trace.as_ref().ok_or_else(|| {
        anyhow!("training_witness 缺少 round_trace：严格模式下拒绝证明/验证")
    })?;
    if matches!(optimizer.as_str(), "momentum" | "adam") {
        if trace.steps.is_empty() {
            return Err(anyhow!("optimizer={optimizer} 需要非空 round_trace.steps"));
        }
        for (idx, step) in trace.steps.iter().enumerate() {
            let kind = step
                .optimizer_kind
                .as_deref()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if kind.is_empty() {
                return Err(anyhow!(
                    "round_trace steps[{idx}] 缺少 optimizer_kind（期望 {optimizer}）"
                ));
            }
            if kind != optimizer {
                return Err(anyhow!(
                    "round_trace steps[{idx}] optimizer_kind={} 与 gradients.optimizer={} 不一致",
                    kind,
                    optimizer
                ));
            }
            if step
                .momentum_prev_digest_hex
                .as_deref()
                .map(str::trim)
                .unwrap_or("")
                .is_empty()
                || step
                    .momentum_next_digest_hex
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .is_empty()
            {
                return Err(anyhow!(
                    "round_trace steps[{idx}] 缺少 momentum_prev/next_digest_hex"
                ));
            }
            if optimizer == "adam"
                && (step
                    .variance_prev_digest_hex
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .is_empty()
                    || step
                        .variance_next_digest_hex
                        .as_deref()
                        .map(str::trim)
                        .unwrap_or("")
                        .is_empty())
            {
                return Err(anyhow!(
                    "round_trace steps[{idx}] optimizer=adam 缺少 variance_prev/next_digest_hex"
                ));
            }
        }
    } else if gradient_record.momentum.unwrap_or(0.0).abs() > f64::EPSILON {
        return Err(anyhow!(
            "gradients.momentum={} 但 optimizer=sgd；请显式设置 optimizer=momentum",
            gradient_record.momentum.unwrap_or_default()
        ));
    }

    let dp_requested = gradient_record.use_private_sgd.unwrap_or(false)
        || gradient_record.noise_multiplier.unwrap_or(0.0).abs() > f64::EPSILON;
    if dp_requested {
        if trace.steps.is_empty() {
            return Err(anyhow!("DP-SGD 语义要求 round_trace.steps 非空"));
        }
        let has_clipping = trace.steps.iter().any(|step| {
            step.grad_norm.is_some()
                || step.clipped_grad_norm.is_some()
                || step.clip_bound.is_some()
        });
        if !has_clipping {
            return Err(anyhow!(
                "DP-SGD 语义要求 round_trace 至少包含 grad_norm/clipped_grad_norm/clip_bound"
            ));
        }
        let has_accountant = trace.steps.iter().any(|step| {
            step.epsilon_step.is_some()
                || step.delta_step.is_some()
                || step.epsilon_accum.is_some()
                || step.delta_accum.is_some()
        });
        if !has_accountant {
            return Err(anyhow!(
                "DP-SGD 语义要求 round_trace 至少包含 epsilon/delta accountant 字段"
            ));
        }
        let has_noise = trace
            .steps
            .iter()
            .any(|step| step.noise_norm.is_some() || step.noisy_grad_norm.is_some());
        if !has_noise {
            return Err(anyhow!(
                "DP-SGD 语义要求 round_trace 至少包含 noise_norm/noisy_grad_norm 字段"
            ));
        }
    }

    Ok(())
}

#[derive(Clone, Debug, Default)]
pub struct ProofSourcePaths {
    pub params: Option<PathBuf>,
    pub witness: Option<PathBuf>,
    pub training_witness: Option<PathBuf>,
    pub model: Option<PathBuf>,
    pub lookup_meta: Option<PathBuf>,
    pub quant_meta: Option<PathBuf>,
    pub weights_old: Option<PathBuf>,
    pub weights_new: Option<PathBuf>,
    pub gradients: Option<PathBuf>,
    pub privacy_params: Option<PathBuf>,
    pub privacy_trace: Option<PathBuf>,
    pub sigma_lookup: Option<PathBuf>,
}

impl ProofSourcePaths {
    fn from_json(value: &Value, base_dir: Option<&Path>) -> Self {
        let mut paths = Self::default();
        if let Some(obj) = value.as_object() {
            for (key, val) in obj {
                if let Some(path_str) = val.as_str() {
                    let resolved = Self::resolve(base_dir, path_str);
                    match key.as_str() {
                        "params" => paths.params = Some(resolved),
                        "witness" => paths.witness = Some(resolved),
                        "training_witness" => paths.training_witness = Some(resolved),
                        "model" => paths.model = Some(resolved),
                        "lookup_meta" => paths.lookup_meta = Some(resolved),
                        "quant_meta" => paths.quant_meta = Some(resolved),
                        "weights_old" => paths.weights_old = Some(resolved),
                        "weights_new" => paths.weights_new = Some(resolved),
                        "gradients" => paths.gradients = Some(resolved),
                        "privacy_params" => paths.privacy_params = Some(resolved),
                        "privacy_trace" => paths.privacy_trace = Some(resolved),
                        "sigma_lookup" => paths.sigma_lookup = Some(resolved),
                        _ => {}
                    }
                }
            }
        }
        paths
    }

    fn resolve(base_dir: Option<&Path>, raw: &str) -> PathBuf {
        let candidate = PathBuf::from(raw);
        if candidate.is_absolute() {
            candidate
        } else if let Some(base) = base_dir {
            base.join(&candidate)
        } else {
            candidate
        }
    }
}

#[derive(Clone, Debug)]
pub struct LeafCommitmentData {
    pub proof_hash: Fp,
    pub input_hash: Fp,
    pub metadata_hash: Fp,
    pub witness_digest: Option<Fp>,
    pub commitment: Fp,
}

/// 叶子证明记录（从 `.proof` JSON 解析）
#[derive(Clone, Debug)]
pub struct ProofRecord {
    pub path: PathBuf,
    pub proof_type: String,
    pub transcript: Option<String>,
    pub proof_hex: String,
    pub proof_bytes: Vec<u8>,
    pub public_inputs_hex: Vec<String>,
    pub public_inputs: Vec<Fp>,
    pub leaf: LeafCommitmentData,
    pub witness_digest_hex: Option<String>,
    pub vk_hash_hex: Option<String>,
    pub fixed_weights: Option<bool>,
    pub weights_digest_hex: Option<String>,
    pub params_k: Option<u32>,
    pub circuit_variant: Option<String>,
    pub source: ProofSourcePaths,
    pub raw: Value,
}

impl ProofRecord {
    pub fn from_file(path: &Path) -> Result<Self> {
        let text =
            fs::read_to_string(path).with_context(|| format!("读取证明文件 {:?} 失败", path))?;
        let raw: Value = serde_json::from_str(&text)
            .with_context(|| format!("解析证明 JSON {:?} 失败", path))?;

        let proof_type = raw
            .get("proof_type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let transcript = raw
            .get("transcript")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let circuit_variant = raw
            .get("circuit_variant")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let params_k = raw
            .get("params_k")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let vk_hash_hex = raw
            .get("vk_hash_hex")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let fixed_weights = raw.get("fixed_weights").and_then(|v| v.as_bool());
        let weights_digest_hex = raw
            .get("weights_digest_hex")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let proof_hex = raw
            .get("proof_hex")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("证明 JSON {:?} 缺少 proof_hex", path))?
            .to_string();
        let proof_bytes =
            hex::decode(&proof_hex).with_context(|| format!("解析 proof_hex 失败: {:?}", path))?;

        let public_inputs_hex = raw
            .get("public_inputs_hex")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| item.as_str().map(|s| s.to_string()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let public_inputs = public_inputs_hex
            .iter()
            .enumerate()
            .map(|(idx, value)| {
                fp_from_hex(value).with_context(|| format!("public_inputs_hex[{}] 解析失败", idx))
            })
            .collect::<Result<Vec<Fp>>>()?;

        let source_json = raw.get("source").cloned().unwrap_or(Value::Null);
        let source = ProofSourcePaths::from_json(&source_json, path.parent());
        let (witness_digest_hex, witness_digest_fp) = match source.witness.as_ref() {
            Some(witness_path) => match hash_file_digest(witness_path) {
                Ok((hex_val, fp_val)) => (Some(hex_val), Some(fp_val)),
                Err(err) => {
                    warn!("⚠️  计算 witness 哈希失败 ({:?}): {}", witness_path, err);
                    (None, None)
                }
            },
            None => (None, None),
        };

        let proof_hash = hash_bytes_to_fp(&proof_bytes);
        let input_hash = hash_inputs_to_fp(&public_inputs);
        let metadata_hash = hash_leaf_metadata(
            &proof_type,
            circuit_variant.as_deref(),
            vk_hash_hex.as_deref(),
            params_k,
            witness_digest_fp.as_ref(),
        );
        let commitment = poseidon_leaf_commitment(&[proof_hash, input_hash, metadata_hash]);
        let leaf = LeafCommitmentData {
            proof_hash,
            input_hash,
            metadata_hash,
            witness_digest: witness_digest_fp,
            commitment,
        };

        Ok(Self {
            path: path.to_path_buf(),
            proof_type,
            transcript,
            proof_hex,
            proof_bytes,
            public_inputs_hex,
            public_inputs,
            leaf,
            witness_digest_hex,
            vk_hash_hex,
            fixed_weights,
            weights_digest_hex,
            params_k,
            circuit_variant,
            source,
            raw,
        })
    }

    /// 从聚合 JSON 中嵌入的 leaf 记录重建 `ProofRecord`（用于无 leaf 文件的 staged/内存模式自检）。
    ///
    /// 注意：该路径仅保证 leaf commitment/哈希一致性；若要进行“可重放的全证明验证”，需要 leaf 证明 JSON
    /// 或者额外的 source 元数据（params/witness/model/...）。
    pub fn from_embedded_leaf(leaf: &LeafRecord) -> Result<Self> {
        let path = PathBuf::from(&leaf.path);
        let proof_type = leaf.proof_type.clone();
        let transcript = leaf.transcript.clone();
        let circuit_variant = leaf.circuit_variant.clone();
        let params_k = leaf.params_k;
        let vk_hash_hex = leaf.vk_hash_hex.clone();

        let proof_hex = leaf.proof_hex.clone();
        let proof_bytes = hex::decode(proof_hex.trim())
            .with_context(|| format!("解析 embedded leaf proof_hex 失败: {}", leaf.path))?;

        let public_inputs_hex = leaf.public_inputs_hex.clone();
        let public_inputs = public_inputs_hex
            .iter()
            .enumerate()
            .map(|(idx, value)| {
                fp_from_hex(value)
                    .with_context(|| format!("embedded public_inputs_hex[{}] 解析失败", idx))
            })
            .collect::<Result<Vec<Fp>>>()?;

        let (witness_digest_hex, witness_digest_fp) = match leaf.witness_digest_hex.as_deref() {
            Some(hex_str) if !hex_str.trim().is_empty() => {
                let bytes = hex::decode(hex_str.trim()).with_context(|| {
                    format!("解析 embedded witness_digest_hex 失败: {}", leaf.path)
                })?;
                let fp_val = digest_to_fp(&bytes);
                (Some(hex_str.to_string()), Some(fp_val))
            }
            _ => (None, None),
        };

        let proof_hash = hash_bytes_to_fp(&proof_bytes);
        let input_hash = hash_inputs_to_fp(&public_inputs);
        let metadata_hash = hash_leaf_metadata(
            &proof_type,
            circuit_variant.as_deref(),
            vk_hash_hex.as_deref(),
            params_k,
            witness_digest_fp.as_ref(),
        );
        let commitment = poseidon_leaf_commitment(&[proof_hash, input_hash, metadata_hash]);
        let leaf_data = LeafCommitmentData {
            proof_hash,
            input_hash,
            metadata_hash,
            witness_digest: witness_digest_fp,
            commitment,
        };

        if !leaf.proof_hash_hex.is_empty()
            && fp_to_hex(&leaf_data.proof_hash) != leaf.proof_hash_hex
        {
            return Err(anyhow!(
                "embedded leaf {:?} 的 proof_hash_hex 不匹配",
                leaf.path
            ));
        }
        if !leaf.input_hash_hex.is_empty()
            && fp_to_hex(&leaf_data.input_hash) != leaf.input_hash_hex
        {
            return Err(anyhow!(
                "embedded leaf {:?} 的 input_hash_hex 不匹配",
                leaf.path
            ));
        }
        if !leaf.metadata_hash_hex.is_empty()
            && fp_to_hex(&leaf_data.metadata_hash) != leaf.metadata_hash_hex
        {
            return Err(anyhow!(
                "embedded leaf {:?} 的 metadata_hash_hex 不匹配",
                leaf.path
            ));
        }
        if !leaf.leaf_commitment_hex.is_empty()
            && fp_to_hex(&leaf_data.commitment) != leaf.leaf_commitment_hex
        {
            return Err(anyhow!(
                "embedded leaf {:?} 的 leaf_commitment_hex 不匹配",
                leaf.path
            ));
        }

        let mut source = ProofSourcePaths::default();
        source.params = leaf.params_path.as_ref().map(|p| PathBuf::from(p));
        source.witness = leaf.witness_path.as_ref().map(|p| PathBuf::from(p));

        let raw = serde_json::json!({
            "status": "embedded",
            "proof_type": proof_type,
            "transcript": transcript.clone(),
            "circuit_variant": circuit_variant,
            "params_k": params_k,
            "vk_hash_hex": vk_hash_hex,
            "fixed_weights": leaf.fixed_weights,
            "weights_digest_hex": leaf.weights_digest_hex,
            "proof_hex": proof_hex,
            "public_inputs_hex": public_inputs_hex,
            "witness_digest_hex": witness_digest_hex,
        });

        Ok(Self {
            path,
            proof_type,
            transcript,
            proof_hex,
            proof_bytes,
            public_inputs_hex,
            public_inputs,
            leaf: leaf_data,
            witness_digest_hex,
            vk_hash_hex,
            fixed_weights: leaf.fixed_weights,
            weights_digest_hex: leaf.weights_digest_hex.clone(),
            params_k,
            circuit_variant,
            source,
            raw,
        })
    }

    pub fn from_components(
        path: PathBuf,
        proof_type: impl Into<String>,
        circuit_variant: Option<String>,
        params_k: Option<u32>,
        vk_hash_hex: Option<String>,
        proof_bytes: Vec<u8>,
        public_inputs: Vec<Fp>,
        source: ProofSourcePaths,
    ) -> Result<Self> {
        let proof_type = proof_type.into();
        let transcript = ProofTranscript::selected_from_env()?.label().to_string();
        let proof_hex = hex::encode(&proof_bytes);
        let public_inputs_hex = public_inputs.iter().map(fp_to_hex).collect::<Vec<_>>();

        let (witness_digest_hex, witness_digest_fp) = match source.witness.as_ref() {
            Some(witness_path) => match hash_file_digest(witness_path) {
                Ok((hex_val, fp_val)) => (Some(hex_val), Some(fp_val)),
                Err(_) => (None, None),
            },
            None => (None, None),
        };

        let proof_hash = hash_bytes_to_fp(&proof_bytes);
        let input_hash = hash_inputs_to_fp(&public_inputs);
        let metadata_hash = hash_leaf_metadata(
            &proof_type,
            circuit_variant.as_deref(),
            vk_hash_hex.as_deref(),
            params_k,
            witness_digest_fp.as_ref(),
        );
        let commitment = poseidon_leaf_commitment(&[proof_hash, input_hash, metadata_hash]);
        let leaf = LeafCommitmentData {
            proof_hash,
            input_hash,
            metadata_hash,
            witness_digest: witness_digest_fp,
            commitment,
        };

        let raw = serde_json::json!({
            "status": "generated",
            "proof_type": proof_type,
            "transcript": transcript.clone(),
            "circuit_variant": circuit_variant,
            "params_k": params_k,
            "vk_hash_hex": vk_hash_hex,
            "proof_hex": proof_hex,
            "public_inputs_hex": public_inputs_hex,
            "source": {
                "params": source.params.as_ref().map(|p| p.to_string_lossy()),
                "witness": source.witness.as_ref().map(|p| p.to_string_lossy()),
                "training_witness": source.training_witness.as_ref().map(|p| p.to_string_lossy()),
                "model": source.model.as_ref().map(|p| p.to_string_lossy()),
                "lookup_meta": source.lookup_meta.as_ref().map(|p| p.to_string_lossy()),
                "quant_meta": source.quant_meta.as_ref().map(|p| p.to_string_lossy()),
            }
        });

        Ok(ProofRecord {
            path,
            proof_type,
            transcript: Some(transcript.clone()),
            proof_hex,
            proof_bytes,
            public_inputs_hex,
            public_inputs,
            leaf,
            witness_digest_hex,
            vk_hash_hex,
            fixed_weights: None,
            weights_digest_hex: None,
            params_k,
            circuit_variant,
            source,
            raw,
        })
    }

    pub fn with_fixed_weights(
        mut self,
        fixed_weights: Option<bool>,
        weights_digest_hex: Option<String>,
    ) -> Self {
        if let Some(fixed) = fixed_weights {
            self.fixed_weights = Some(fixed);
            self.weights_digest_hex = if fixed { weights_digest_hex } else { None };
            if let Some(obj) = self.raw.as_object_mut() {
                obj.insert("fixed_weights".to_string(), Value::Bool(fixed));
                if fixed {
                    if let Some(digest) = self.weights_digest_hex.as_deref() {
                        obj.insert(
                            "weights_digest_hex".to_string(),
                            Value::String(digest.to_string()),
                        );
                    }
                } else {
                    obj.remove("weights_digest_hex");
                }
            }
        }
        self
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LeafRecord {
    pub path: String,
    pub proof_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
    #[serde(default)]
    pub proof_hex: String,
    #[serde(default)]
    pub public_inputs_hex: Vec<String>,
    pub proof_hash_hex: String,
    pub input_hash_hex: String,
    #[serde(rename = "leaf_commitment_hex", alias = "value_hex", default)]
    pub leaf_commitment_hex: String,
    #[serde(default)]
    pub metadata_hash_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness_digest_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub witness_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params_path: Option<String>,
    pub vk_hash_hex: Option<String>,
    pub params_k: Option<u32>,
    pub circuit_variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_weights: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_digest_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_commitment_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_bound: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta_bound_hex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub noise_seed_hex: Option<String>,
}

impl LeafRecord {
    fn new(record: &ProofRecord) -> Self {
        let (noise_commitment_hex, delta_bound, delta_bound_hex, noise_seed_hex) =
            if record.proof_type.starts_with("dp") {
                let noise_commitment = record
                    .raw
                    .get("noise_commitment_hex")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let delta_bound_val = record.raw.get("delta_bound").and_then(|v| v.as_f64());
                let delta_bound_hex_val = record
                    .raw
                    .get("delta_bound_hex")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let noise_seed_hex = record
                    .raw
                    .get("noise_seed_hex")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                (
                    noise_commitment,
                    delta_bound_val,
                    delta_bound_hex_val,
                    noise_seed_hex,
                )
            } else {
                (None, None, None, None)
            };

        Self {
            path: record.path.to_string_lossy().into_owned(),
            proof_type: record.proof_type.clone(),
            transcript: record.transcript.clone(),
            proof_hex: record.proof_hex.clone(),
            public_inputs_hex: record.public_inputs_hex.clone(),
            proof_hash_hex: fp_to_hex(&record.leaf.proof_hash),
            input_hash_hex: fp_to_hex(&record.leaf.input_hash),
            leaf_commitment_hex: fp_to_hex(&record.leaf.commitment),
            metadata_hash_hex: fp_to_hex(&record.leaf.metadata_hash),
            witness_digest_hex: record.witness_digest_hex.clone(),
            witness_path: record
                .source
                .witness
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            params_path: record
                .source
                .params
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned()),
            vk_hash_hex: record.vk_hash_hex.clone(),
            params_k: record.params_k,
            circuit_variant: record.circuit_variant.clone(),
            fixed_weights: record.fixed_weights,
            weights_digest_hex: record.weights_digest_hex.clone(),
            noise_commitment_hex,
            delta_bound,
            delta_bound_hex,
            noise_seed_hex,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregationLayerRecord {
    pub left_index: usize,
    pub right_index: usize,
    pub aggregated_hex: String,
    #[serde(default = "default_parent_node_type")]
    pub node_type: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregatedProofArtifact {
    pub status: String,
    pub k: u32,
    pub leaves: Vec<LeafRecord>,
    pub layers: Vec<AggregationLayerRecord>,
    pub root_hex: String,
}

impl AggregatedProofArtifact {
    pub fn verify(&self) -> Result<()> {
        if self.leaves.len() < 2 {
            return Err(anyhow!("聚合至少需要两个叶子"));
        }

        let mut nodes: Vec<NodeData> = Vec::new();
        for leaf in &self.leaves {
            let leaf_path = Path::new(&leaf.path);
            let record = if leaf_path.exists() {
                let record = ProofRecord::from_file(leaf_path)
                    .with_context(|| format!("验证叶子 {:?} 失败", leaf.path))?;
                // 仅当 leaf 证明 JSON 存在时才做“可重放的全验证”（需要完整 source 字段）。
                LeafVerifier::verify(&record)
                    .with_context(|| format!("叶子 {:?} 证明验证失败", leaf.path))?;
                record
            } else {
                // 允许“无 leaf 文件”的聚合产物自检：使用聚合 JSON 中已嵌入的
                // proof/public_inputs/vk_hash/params_k 等信息重建 leaf commitment，
                // 以便 staged/内存模式也能完成聚合自检。
                ProofRecord::from_embedded_leaf(leaf)
                    .with_context(|| format!("从聚合记录重建叶子 {:?} 失败", leaf.path))?
            };
            if !leaf.proof_hex.is_empty() && leaf.proof_hex != record.proof_hex {
                return Err(anyhow!("叶子 {:?} 的 proof_hex 不匹配", leaf.path));
            }
            if !leaf.public_inputs_hex.is_empty()
                && leaf.public_inputs_hex != record.public_inputs_hex
            {
                return Err(anyhow!(
                    "叶子 {:?} 的 public_inputs_hex 与记录不一致",
                    leaf.path
                ));
            }
            if fp_to_hex(&record.leaf.proof_hash) != leaf.proof_hash_hex
                || fp_to_hex(&record.leaf.input_hash) != leaf.input_hash_hex
            {
                return Err(anyhow!("叶子 {:?} 的基础哈希与记录不匹配", leaf.path));
            }
            if !leaf.metadata_hash_hex.is_empty()
                && fp_to_hex(&record.leaf.metadata_hash) != leaf.metadata_hash_hex
            {
                return Err(anyhow!(
                    "叶子 {:?} 的 metadata_hash 与记录不匹配",
                    leaf.path
                ));
            }
            if !leaf.leaf_commitment_hex.is_empty()
                && fp_to_hex(&record.leaf.commitment) != leaf.leaf_commitment_hex
            {
                return Err(anyhow!("叶子 {:?} 的 commitment 与记录不匹配", leaf.path));
            }
            if let (Some(expected), Some(actual)) =
                (&leaf.witness_digest_hex, &record.witness_digest_hex)
            {
                if expected != actual {
                    return Err(anyhow!("叶子 {:?} 的 witness_digest_hex 不匹配", leaf.path));
                }
            }
            match (&leaf.vk_hash_hex, &record.vk_hash_hex) {
                (Some(expected), Some(actual)) if expected != actual => {
                    return Err(anyhow!("叶子 {:?} 的 vk_hash_hex 不匹配", leaf.path));
                }
                (Some(_), None) => {
                    return Err(anyhow!(
                        "叶子 {:?} 缺少 vk_hash_hex，但聚合记录中存在",
                        leaf.path
                    ));
                }
                _ => {}
            }
            if let (Some(expected), Some(actual)) = (leaf.params_k, record.params_k) {
                if expected != actual {
                    return Err(anyhow!("叶子 {:?} 的 params_k 不匹配", leaf.path));
                }
            }
            if let (Some(expected), Some(actual)) = (&leaf.circuit_variant, &record.circuit_variant)
            {
                if expected != actual {
                    return Err(anyhow!("叶子 {:?} 的 circuit_variant 不匹配", leaf.path));
                }
            }
            nodes.push(NodeData {
                value: record.leaf.commitment,
            });
        }

        for layer in &self.layers {
            if layer.left_index >= nodes.len() || layer.right_index >= nodes.len() {
                return Err(anyhow!("聚合层索引越界"));
            }
            let left = nodes[layer.left_index].clone();
            let right = nodes[layer.right_index].clone();
            let aggregated = compute_parent_value(self.k, &left, &right)?;
            if fp_to_hex(&aggregated) != layer.aggregated_hex {
                return Err(anyhow!("聚合层输出与记录不匹配"));
            }
            nodes.push(NodeData { value: aggregated });
        }

        let root = nodes.last().ok_or_else(|| anyhow!("聚合结果为空"))?.value;
        if fp_to_hex(&root) != self.root_hex {
            return Err(anyhow!("聚合根值与记录不匹配"));
        }
        Ok(())
    }
}

#[cfg(feature = "with_rust_kzg")]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KzgNodeProof {
    pub commitment_b64: String,
    pub z_hex: String,
    pub y_hex: String,
    pub proof_b64: String,
}

#[cfg(feature = "with_rust_kzg")]
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AggregatedKZGArtifact {
    pub status: String,
    pub k: u32,
    pub srs_path: String,
    pub leaves: Vec<LeafRecord>,
    pub nodes: Vec<KzgNodeProof>,
    pub layers: Vec<AggregationLayerRecord>,
    pub root_hex: String,
}

#[derive(Clone)]
struct NodeData {
    value: Fp,
}

struct LeafVerifier;

impl LeafVerifier {
    pub fn verify(record: &ProofRecord) -> Result<()> {
        let mut _guards = Vec::new();
        if let Some(expected_raw) = record.transcript.as_deref() {
            let expected = ProofTranscript::parse(expected_raw)
                .with_context(|| format!("解析 proof transcript 失败: {}", expected_raw))?;
            if let Ok(env_raw) = std::env::var("PROXYZK_PROOF_TRANSCRIPT") {
                let env_kind = ProofTranscript::parse(&env_raw)
                    .with_context(|| format!("解析 PROXYZK_PROOF_TRANSCRIPT 失败: {}", env_raw))?;
                if env_kind != expected {
                    return Err(anyhow!(
                        "证明 transcript 不匹配: proof={} env={}; 请设置 PROXYZK_PROOF_TRANSCRIPT={}（或取消该环境变量）",
                        expected.label(),
                        env_kind.label(),
                        expected.label()
                    ));
                }
            }
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_PROOF_TRANSCRIPT",
                expected.label().to_string(),
            ));
        }

        match LeafCircuitKind::detect(record) {
            Some(LeafCircuitKind::TrainingEnhanced) => Self::verify_training_enhanced(record),
            Some(LeafCircuitKind::InferenceBasic) => Self::verify_inference_basic(record),
            Some(LeafCircuitKind::InferenceEnhanced) => Self::verify_inference_enhanced(record),
            Some(LeafCircuitKind::Dp) => Self::verify_dp(record),
            Some(LeafCircuitKind::DpEnhanced) => Self::verify_dp_enhanced(record),
            Some(LeafCircuitKind::MutualBasic) => Self::verify_mutual_basic(record),
            Some(LeafCircuitKind::MutualEnhanced) => Self::verify_mutual_enhanced(record),
            None => {
                warn!(
                    "⚠️  暂未为 proof_type={} / circuit_variant={:?} 启用 LeafVerifier，继续使用哈希承诺。",
                    record.proof_type, record.circuit_variant
                );
                Ok(())
            }
        }
    }

    fn verify_training_enhanced(record: &ProofRecord) -> Result<()> {
        let params_path = record
            .source
            .params
            .as_ref()
            .ok_or_else(|| anyhow!("training_enhanced 证明缺少 params 路径"))?;
        let weights_old_path = record
            .source
            .weights_old
            .as_ref()
            .ok_or_else(|| anyhow!("training_enhanced 证明缺少 weights_old 路径"))?;
        let weights_new_path = record
            .source
            .weights_new
            .as_ref()
            .ok_or_else(|| anyhow!("training_enhanced 证明缺少 weights_new 路径"))?;
        let gradients_path = record
            .source
            .gradients
            .as_ref()
            .ok_or_else(|| anyhow!("training_enhanced 证明缺少 gradients 路径"))?;
        let witness_path = record
            .source
            .training_witness
            .as_ref()
            .ok_or_else(|| anyhow!("training_enhanced 证明缺少 training_witness 路径"))?;

        let weights_before = fp_array_from_cached(weights_old_path, "weights")?;
        let weights_after = fp_array_from_cached(weights_new_path, "weights")?;
        let gradient_record = load_gradient_record_from_path(gradients_path)?;
        let learning_rate = gradient_record.learning_rate;
        let derived_gradients = derive_gradients(&weights_before, &weights_after, learning_rate)?;
        if gradient_record.gradients.is_empty() {
            return Err(anyhow!("gradients 文件为空：{:?}", gradients_path));
        }
        if gradient_record.gradients.len() != derived_gradients.len() {
            return Err(anyhow!(
                "gradients 长度与权重长度不一致: file={}, expected={}",
                gradient_record.gradients.len(),
                derived_gradients.len()
            ));
        }
        if let Some((idx, (from_file, derived))) = gradient_record
            .gradients
            .iter()
            .zip(derived_gradients.iter())
            .enumerate()
            .find(|(_, (from_file, derived))| *from_file != *derived)
        {
            return Err(anyhow!(
                "gradients 与权重差不一致 (idx={}): file={}, derived={}",
                idx,
                fp_to_hex(from_file),
                fp_to_hex(derived)
            ));
        }
        let weight_len = weights_before.len();

        let training_witness = load_training_witness_file(witness_path)?;
        validate_training_optimizer_dp_semantics(&gradient_record, training_witness.as_ref())?;
        let trace_has_digest_binding = training_witness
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
                training_witness.as_ref(),
                &weights_before,
                &gradient_record.gradients,
                &weights_after,
            )?;
        }
        let optimizer_dp_witness =
            build_optimizer_dp_witness_from_trace(&gradient_record, training_witness.as_ref())?;
        let lookup_meta = load_lookup_meta_hint(witness_path, record.source.lookup_meta.as_ref())?;
        let forward = ForwardWitness::from_training_witness_with_meta(
            training_witness.as_ref(),
            lookup_meta.as_deref(),
        )
        .map_err(|e| anyhow!("构建 ForwardWitness 失败: {e}"))?
        .ok_or_else(|| anyhow!("training_witness 缺少前向数据，无法验证增强训练证明"))?;

        // 若 leaf artifact 显式标记了 fixed_weights，则在验证时强制对齐（避免外部 env 污染）。
        let mut _guards = Vec::new();
        if let Some(fixed) = record.fixed_weights {
            let scope = if fixed { "training" } else { "none" };
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_SCOPE",
                scope.to_string(),
            ));
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_TRAINING",
                if fixed { "1" } else { "0" }.to_string(),
            ));
        }
        let fixed_weights_for_key = record
            .fixed_weights
            .unwrap_or_else(crate::utils::fixed_weights::fixed_weights_enabled_training);
        let (computed_hex, computed_bytes) = if fixed_weights_for_key {
            digest_training_layer_params_hex_and_bytes(training_witness.as_ref())?
        } else {
            (String::new(), [0u8; 32])
        };
        let weights_digest_hex = if fixed_weights_for_key {
            record
                .weights_digest_hex
                .clone()
                .unwrap_or_else(|| computed_hex.clone())
        } else {
            String::new()
        };
        let weights_digest_for_key = if fixed_weights_for_key {
            Some(weights_digest_hex.clone())
        } else {
            None
        };
        let mut digest_bytes = computed_bytes;
        if fixed_weights_for_key {
            if let Ok(decoded) = hex::decode(weights_digest_hex.trim()) {
                if decoded.len() == 32 {
                    let mut tmp = [0u8; 32];
                    tmp.copy_from_slice(&decoded);
                    digest_bytes = tmp;
                }
            }
        }
        let bound_digest_bytes = if fixed_weights_for_key
            && fixed_weights_binding_mode() == FixedWeightsBindingMode::Digest
        {
            Some(digest_bytes)
        } else {
            None
        };
        let layer_count = forward.layer_count();

        let mut generator: ProofGenerator<TrainingEnhancedCircuit> =
            ProofGenerator::new(record.params_k.unwrap_or(17));
        generator.load_params(params_path)?;
        let circuit = TrainingEnhancedCircuit::with_forward(
            weights_before,
            gradient_record.gradients,
            weights_after,
            learning_rate,
            0,
            Some(forward),
        )
        .with_bound_weights_digest(bound_digest_bytes)
        .with_optimizer_dp_witness(optimizer_dp_witness);

        let public_inputs = circuit.public_inputs();
        let student_len = training_witness.as_ref().softmax_outputs.student.len();
        let key_shape = format!(
            "weights_len={} layers={} student_len={}",
            weight_len, layer_count, student_len
        );
        let cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "training_enhanced",
            &key_shape,
            fixed_weights_for_key,
            weights_digest_for_key.as_deref(),
        );
        let (keypair, _) = generator.prepare_keypair_cached(&circuit, cache_key)?;
        generator.verify_with_vk(keypair.as_ref(), &record.proof_bytes, &public_inputs)?;
        Self::check_vk_hash(record, &keypair.vk)?;
        Ok(())
    }

    fn verify_inference_basic(record: &ProofRecord) -> Result<()> {
        let witness_path = record
            .source
            .witness
            .as_ref()
            .ok_or_else(|| anyhow!("inference_basic 证明缺少 witness 路径"))?;
        let params_path = record
            .source
            .params
            .as_ref()
            .ok_or_else(|| anyhow!("inference_basic 证明缺少 params 路径"))?;

        let witness_json = cached_json(witness_path)?;
        let inputs = read_fp_array(&witness_json, "inputs")
            .or_else(|_| read_fp_array(&witness_json, "input_data"))
            .context("witness 中缺少 inputs/input_data")?;
        let outputs = read_fp_array(&witness_json, "outputs")
            .or_else(|_| read_fp_array(&witness_json, "output"))
            .context("witness 中缺少 outputs/output")?;

        if inputs.len() != outputs.len() {
            return Err(anyhow!(
                "推理 witness 输入/输出长度不一致: in={}, out={}",
                inputs.len(),
                outputs.len()
            ));
        }

        let circuit = InferenceCircuit {
            inputs: inputs.clone(),
            outputs: outputs.clone(),
        };

        let mut generator: ProofGenerator<InferenceCircuit> =
            ProofGenerator::new(record.params_k.unwrap_or(17));
        generator.load_params(params_path)?;

        let key_shape = format!("len={}", inputs.len());
        let cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "inference_basic",
            &key_shape,
            false,
            None,
        );
        let (keypair, _) = generator.prepare_keypair_cached(&circuit, cache_key)?;
        generator.verify_with_vk(keypair.as_ref(), &record.proof_bytes, &[])?;
        Self::check_vk_hash(record, &keypair.vk)?;
        Ok(())
    }

    fn verify_inference_enhanced(record: &ProofRecord) -> Result<()> {
        let witness_path = record
            .source
            .witness
            .as_ref()
            .ok_or_else(|| anyhow!("inference_enhanced 证明缺少 witness 路径"))?;
        let params_path = record
            .source
            .params
            .as_ref()
            .ok_or_else(|| anyhow!("inference_enhanced 证明缺少 params 路径"))?;
        let model_path = record
            .source
            .model
            .as_ref()
            .ok_or_else(|| anyhow!("inference_enhanced 证明缺少 model(ONNX) 路径"))?;

        let mut _guards = Vec::new();
        if let Some(fixed) = record.fixed_weights {
            let scope = if fixed { "inference" } else { "none" };
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_SCOPE",
                scope.to_string(),
            ));
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS",
                if fixed { "1" } else { "0" }.to_string(),
            ));
        }
        let fixed_weights_for_key = record
            .fixed_weights
            .unwrap_or_else(crate::utils::fixed_weights::fixed_weights_enabled_inference);

        let quant_meta = record.source.quant_meta.clone();
        let lookup_meta = record.source.lookup_meta.clone();

        let (witness, _) =
            InferenceWitness::from_paths(model_path, witness_path, quant_meta, lookup_meta)?;
        let weights_digest_for_key = if fixed_weights_for_key {
            record
                .weights_digest_hex
                .as_deref()
                .map(|s| s.to_string())
                .or_else(|| {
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
                            ),
                    ))
                })
        } else {
            None
        };

        let relu_table = build_relu_table_for_inference_witness(&witness)?;
        let softmax_table = build_softmax_table_for_inference_witness(&witness)?;
        let mut generator: ProofGenerator<InferenceEnhancedCircuit> =
            ProofGenerator::new(record.params_k.unwrap_or(17));
        generator.load_params(params_path)?;

        let stage_chunk = StageChunk {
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
        };
        let stage_witness = witness.build_stage_witness(&stage_chunk)?;
        let stage_in_len = stage_witness.model_input.len();
        let stage_out_len = stage_witness.model_output.len();
        let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
        let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);
        let public_outputs = stage_witness.model_output.clone();
        let circuit = InferenceEnhancedCircuit::new(stage_witness, relu_table, softmax_table);
        let public_inputs = vec![
            public_outputs,
            vec![stage_output_hash],
            vec![stage_output_hash],
            vec![stage_input_hash],
        ];

        let key_shape = format!(
            "layers={} in_len={} out_len={}",
            witness.layers.len(),
            stage_in_len,
            stage_out_len
        );
        let cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "inference_enhanced",
            &key_shape,
            fixed_weights_for_key,
            weights_digest_for_key.as_deref(),
        );
        let (keypair, _) = generator.prepare_keypair_cached(&circuit, cache_key)?;
        generator.verify_with_vk(keypair.as_ref(), &record.proof_bytes, &public_inputs)?;
        Self::check_vk_hash(record, &keypair.vk)?;
        Ok(())
    }

    fn verify_dp(record: &ProofRecord) -> Result<()> {
        let witness_path = record
            .source
            .witness
            .as_ref()
            .ok_or_else(|| anyhow!("dp 证明缺少 witness 路径"))?;
        let params_path = record
            .source
            .params
            .as_ref()
            .ok_or_else(|| anyhow!("dp 证明缺少 params 路径"))?;

        let dp_json = cached_json(witness_path)?;
        let original_fp = read_fp_array(&dp_json, "original")?;
        let noise_fp = read_fp_array(&dp_json, "noise")?;
        if original_fp.len() != noise_fp.len() {
            return Err(anyhow!(
                "dp witness 长度不一致: original={}, noise={}",
                original_fp.len(),
                noise_fp.len()
            ));
        }

        let noise_f64 = read_f64_array(&dp_json, "noise")?;
        let noise_len = noise_fp.len();
        let noise_seed = dp_json
            .get("noise_seed")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| anyhow!("dp witness 缺少 noise_seed"))?;
        let sigma_lookup_path = dp_json
            .get("sigma_lookup_file")
            .and_then(|v| v.as_str())
            .map(|p| ProofSourcePaths::resolve(witness_path.parent(), p))
            .ok_or_else(|| anyhow!("dp witness 缺少 sigma_lookup_file"))?;
        verify_sigma_lookup_file(&sigma_lookup_path)?;
        let (state_trace, _, _) = dp_prf_trace_from_seed(noise_seed, noise_len);
        for (idx, (state_val, observed)) in state_trace.iter().zip(noise_f64.iter()).enumerate() {
            let expected = (*state_val - DP_PRF_SHIFT) as f64;
            if (expected - observed).abs() > 1e-6 {
                return Err(anyhow!(
                    "dp witness noise[{idx}] 与 noise_seed 不一致: witness={observed}, expected={expected}"
                ));
            }
        }

        let privacy_params_json = load_optional_json(record.source.privacy_params.as_ref())?;
        let privacy_trace_json = load_optional_json(record.source.privacy_trace.as_ref())?;
        let round_meta = dp_json
            .get("round")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);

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

        if noise_bound_float == 0.0 {
            if let Some(ref params) = privacy_params_json {
                if let Some(bounds) = params.get("noise_bounds") {
                    if let Some(val) = bounds.get("upper") {
                        noise_bound_float = json_value_to_f64(val)?;
                    }
                }
                if noise_bound_float == 0.0 {
                    if let Some(sigma_val) = params.get("noise_params").and_then(|v| v.get("sigma"))
                    {
                        let sigma = json_value_to_f64(sigma_val)?;
                        noise_bound_float = sigma * 6.0;
                    }
                }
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
            if let Some(ref trace) = privacy_trace_json {
                if let Some(res) = trace.get("result") {
                    if let Some(val) = res.get("delta_bound").or_else(|| res.get("delta")) {
                        delta_bound_val = json_value_to_f64(val)?;
                    }
                }
            }
        }
        if delta_bound_val == 0.0 {
            delta_bound_val = delta.max(1e-9);
        }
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

        if let Some(clipping_trace) = dp_json.get("clipping_trace").and_then(|v| v.as_array()) {
            for (idx, entry) in clipping_trace.iter().enumerate() {
                let grad_norm = entry
                    .get("grad_norm")
                    .map(json_value_to_f64)
                    .transpose()?
                    .unwrap_or(0.0);
                let clipped_norm = entry
                    .get("clipped_norm")
                    .map(json_value_to_f64)
                    .transpose()?
                    .unwrap_or(grad_norm);
                let clip_bound = entry
                    .get("clip_bound")
                    .or_else(|| entry.get("max_norm"))
                    .map(json_value_to_f64)
                    .transpose()?
                    .unwrap_or(clipped_norm.max(grad_norm));
                if clipped_norm - clip_bound > 1e-9 {
                    return Err(anyhow!(
                        "clipping_trace[{idx}] clipped_norm 超过 clip_bound: {} > {}",
                        clipped_norm,
                        clip_bound
                    ));
                }
                if clipped_norm - grad_norm > 1e-9 {
                    return Err(anyhow!(
                        "clipping_trace[{idx}] clipped_norm 不应大于 grad_norm: {} > {}",
                        clipped_norm,
                        grad_norm
                    ));
                }
            }
        }

        if let Some(accountant_trace) = dp_json.get("accountant_trace").and_then(|v| v.as_array()) {
            let mut eps_acc = 0.0_f64;
            let mut delta_acc = 0.0_f64;
            for (idx, entry) in accountant_trace.iter().enumerate() {
                let eps_step = entry
                    .get("epsilon_step")
                    .or_else(|| entry.get("eps_step"))
                    .map(json_value_to_f64)
                    .transpose()?
                    .unwrap_or(0.0);
                let delta_step = entry
                    .get("delta_step")
                    .map(json_value_to_f64)
                    .transpose()?
                    .unwrap_or(0.0);
                eps_acc += eps_step;
                delta_acc += delta_step;
                if let Some(expected_eps) = entry.get("epsilon_accum") {
                    let expected = json_value_to_f64(expected_eps)?;
                    if (expected - eps_acc).abs() > 1e-6 {
                        return Err(anyhow!(
                            "accountant_trace[{idx}] epsilon_accum 不匹配: expected={} actual={}",
                            expected,
                            eps_acc
                        ));
                    }
                }
                if let Some(expected_delta) = entry.get("delta_accum") {
                    let expected = json_value_to_f64(expected_delta)?;
                    if (expected - delta_acc).abs() > 1e-6 {
                        return Err(anyhow!(
                            "accountant_trace[{idx}] delta_accum 不匹配: expected={} actual={}",
                            expected,
                            delta_acc
                        ));
                    }
                }
            }
            if (eps_acc - epsilon_round).abs() > 1e-6 {
                return Err(anyhow!(
                    "accountant_trace epsilon 累积与 witness epsilon_accum 不一致: trace={} witness={}",
                    eps_acc,
                    epsilon_round
                ));
            }
            if (delta_acc - delta).abs() > 1e-6 {
                return Err(anyhow!(
                    "accountant_trace delta 累积与 witness delta 不一致: trace={} witness={}",
                    delta_acc,
                    delta
                ));
            }
        }

        let noise_bound_fp = f64_to_fp(noise_bound_float)?;
        if noise_slack_fp.len() != noise_fp.len() {
            return Err(anyhow!(
                "noise_slack 与 noise 长度不一致: {} vs {}",
                noise_slack_fp.len(),
                noise_fp.len()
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

        let mut generator: ProofGenerator<DPCircuit> =
            ProofGenerator::new(record.params_k.unwrap_or(17));
        generator.load_params(params_path)?;

        let public_inputs = circuit.public_inputs();
        let key_shape = format!("len={}", noise_fp.len());
        let cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "dp",
            &key_shape,
            false,
            None,
        );
        let (keypair, _) = generator.prepare_keypair_cached(&circuit, cache_key)?;
        generator.verify_with_vk(keypair.as_ref(), &record.proof_bytes, &public_inputs)?;
        Self::check_vk_hash(record, &keypair.vk)?;
        Ok(())
    }

    fn verify_mutual_basic(record: &ProofRecord) -> Result<()> {
        let witness_path = record
            .source
            .witness
            .as_ref()
            .ok_or_else(|| anyhow!("mutual 证明缺少 witness 路径"))?;
        let params_path = record
            .source
            .params
            .as_ref()
            .ok_or_else(|| anyhow!("mutual 证明缺少 params 路径"))?;

        let witness_json = read_json_file(witness_path)?;
        let model_a = read_fp_array(&witness_json, "model_a")?;
        let model_b = read_fp_array(&witness_json, "model_b")?;
        if model_a.len() != model_b.len() {
            return Err(anyhow!(
                "互学习 witness 长度不一致: model_a={}, model_b={}",
                model_a.len(),
                model_b.len()
            ));
        }

        // 若 leaf artifact 显式标记了 fixed_weights，则在验证时强制对齐（避免外部 env 污染）。
        let mut _guards = Vec::new();
        _guards.push(ScopedEnvVar::set(
            "PROXYZK_MUTUAL_ENABLE_KL",
            "0".to_string(),
        ));
        if let Some(fixed) = record.fixed_weights {
            let scope = if fixed { "mutual" } else { "none" };
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_SCOPE",
                scope.to_string(),
            ));
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_MUTUAL",
                if fixed { "1" } else { "0" }.to_string(),
            ));
        }
        let fixed_weights_for_key = record
            .fixed_weights
            .unwrap_or_else(crate::utils::fixed_weights::fixed_weights_enabled_mutual);
        let weights_digest_for_key = if fixed_weights_for_key {
            record
                .weights_digest_hex
                .as_deref()
                .map(|s| s.to_string())
                .or_else(|| Some(digest_fp_values_hex(model_a.iter().chain(model_b.iter()))))
        } else {
            None
        };

        let mut generator: ProofGenerator<MutualLearningCircuit> =
            ProofGenerator::new(record.params_k.unwrap_or(17));
        generator.load_params(params_path)?;
        let model_len = model_a.len();
        let circuit = MutualLearningCircuit::new_basic(model_a, model_b);
        let public_inputs = circuit.public_inputs();
        let key_shape = format!("len={model_len} kl=0");
        let cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "mutual_basic",
            &key_shape,
            fixed_weights_for_key,
            weights_digest_for_key.as_deref(),
        );
        let (keypair, _) = generator.prepare_keypair_cached(&circuit, cache_key)?;
        generator.verify_with_vk(keypair.as_ref(), &record.proof_bytes, &public_inputs)?;
        Self::check_vk_hash(record, &keypair.vk)?;
        Ok(())
    }

    fn verify_dp_enhanced(record: &ProofRecord) -> Result<()> {
        Self::verify_dp(record)
    }

    fn verify_mutual_enhanced(record: &ProofRecord) -> Result<()> {
        let training_path = record
            .source
            .training_witness
            .as_ref()
            .ok_or_else(|| anyhow!("mutual_enhanced 证明缺少 training_witness 路径"))?;
        let training_witness = load_training_witness_file(training_path)?;
        let lookup_meta = load_lookup_meta_hint(training_path, record.source.lookup_meta.as_ref())?;
        let mut _guards = Vec::new();
        _guards.push(ScopedEnvVar::set(
            "PROXYZK_MUTUAL_ENABLE_KL",
            "1".to_string(),
        ));
        if let Some(fixed) = record.fixed_weights {
            let scope = if fixed { "mutual" } else { "none" };
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_SCOPE",
                scope.to_string(),
            ));
            _guards.push(ScopedEnvVar::set(
                "PROXYZK_FIXED_WEIGHTS_MUTUAL",
                if fixed { "1" } else { "0" }.to_string(),
            ));
        }
        let fixed_weights_for_key = record
            .fixed_weights
            .unwrap_or_else(crate::utils::fixed_weights::fixed_weights_enabled_mutual);
        let (computed_hex, computed_bytes) = if fixed_weights_for_key {
            digest_training_layer_params_hex_and_bytes(training_witness.as_ref())?
        } else {
            (String::new(), [0u8; 32])
        };
        let weights_digest_hex = if fixed_weights_for_key {
            record
                .weights_digest_hex
                .clone()
                .unwrap_or_else(|| computed_hex.clone())
        } else {
            String::new()
        };
        let weights_digest_for_key = if fixed_weights_for_key {
            Some(weights_digest_hex.clone())
        } else {
            None
        };
        let mut digest_bytes = computed_bytes;
        if fixed_weights_for_key {
            if let Ok(decoded) = hex::decode(weights_digest_hex.trim()) {
                if decoded.len() == 32 {
                    let mut tmp = [0u8; 32];
                    tmp.copy_from_slice(&decoded);
                    digest_bytes = tmp;
                }
            }
        }
        let bound_digest_bytes = if fixed_weights_for_key
            && fixed_weights_binding_mode() == FixedWeightsBindingMode::Digest
        {
            Some(digest_bytes)
        } else {
            None
        };
        let circuit =
            MutualLearningCircuit::new_enhanced(training_witness.as_ref(), lookup_meta.as_deref())
                .map_err(|e| anyhow!("构建互学习增强电路失败: {e}"))?
                .with_bound_weights_digest(bound_digest_bytes);

        let params_path = record
            .source
            .params
            .as_ref()
            .ok_or_else(|| anyhow!("mutual_enhanced 证明缺少 params 路径"))?;
        let mut generator: ProofGenerator<MutualLearningCircuit> =
            ProofGenerator::new(record.params_k.unwrap_or(17));
        generator.load_params(params_path)?;
        let public_inputs = circuit.public_inputs();
        let teacher_len = training_witness.as_ref().softmax_outputs.teacher.len();
        let student_len = training_witness.as_ref().softmax_outputs.student.len();
        let key_shape = format!("teacher_len={teacher_len} student_len={student_len} kl=1");
        let cache_key = build_key_cache_key(
            params_path.as_path(),
            generator.params_k(),
            "mutual_enhanced",
            &key_shape,
            fixed_weights_for_key,
            weights_digest_for_key.as_deref(),
        );
        let (keypair, _) = generator.prepare_keypair_cached(&circuit, cache_key)?;
        generator.verify_with_vk(keypair.as_ref(), &record.proof_bytes, &public_inputs)?;
        Self::check_vk_hash(record, &keypair.vk)?;
        Ok(())
    }

    fn check_vk_hash(
        record: &ProofRecord,
        vk: &halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>,
    ) -> Result<()> {
        if let Some(expected) = &record.vk_hash_hex {
            let actual = ProofGenerator::<InferenceCircuit>::vk_hash_hex(vk);
            if &actual != expected {
                return Err(anyhow!("VK 哈希不匹配: 记录={}, 实际={}", expected, actual));
            }
        }
        Ok(())
    }
}

fn verify_sigma_lookup_file(path: &Path) -> Result<()> {
    let text =
        fs::read_to_string(path).with_context(|| format!("读取 sigma_lookup {:?} 失败", path))?;
    let value: Value = serde_json::from_str(&text)
        .with_context(|| format!("解析 sigma_lookup {:?} 失败", path))?;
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
            "sigma_lookup {:?} 数值不匹配 (m={}, a={}, b={}, shift={})",
            path,
            modulus,
            alpha,
            beta,
            shift
        ));
    }
    Ok(())
}

enum LeafCircuitKind {
    TrainingEnhanced,
    InferenceBasic,
    InferenceEnhanced,
    Dp,
    DpEnhanced,
    MutualBasic,
    MutualEnhanced,
}

impl LeafCircuitKind {
    fn detect(record: &ProofRecord) -> Option<Self> {
        match record.circuit_variant.as_deref() {
            Some("training_enhanced") => Some(Self::TrainingEnhanced),
            Some("inference_basic") => Some(Self::InferenceBasic),
            Some("inference_enhanced") => Some(Self::InferenceEnhanced),
            Some("dp") => Some(Self::Dp),
            Some("dp_enhanced") => Some(Self::DpEnhanced),
            Some("mutual_basic") => Some(Self::MutualBasic),
            Some("mutual_enhanced") => Some(Self::MutualEnhanced),
            _ => match record.proof_type.as_str() {
                "inference_basic" => Some(Self::InferenceBasic),
                "inference_enhanced" => Some(Self::InferenceEnhanced),
                "dp" => Some(Self::Dp),
                "dp_enhanced" => Some(Self::DpEnhanced),
                "mutual" => Some(Self::MutualBasic),
                "mutual_enhanced" => Some(Self::MutualEnhanced),
                _ => None,
            },
        }
    }
}

pub struct RecursiveZKAggregator {
    records: Vec<ProofRecord>,
    leaf_paths: Vec<PathBuf>,
    k: u32,
}

impl RecursiveZKAggregator {
    pub fn new(k: u32) -> Self {
        Self {
            records: Vec::new(),
            leaf_paths: Vec::new(),
            k,
        }
    }

    pub fn add_proof(&mut self, record: ProofRecord) {
        self.leaf_paths.push(record.path.clone());
        self.records.push(record);
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn leaf_commitments(&self) -> Vec<Fp> {
        self.records
            .iter()
            .map(|record| record.leaf.commitment)
            .collect()
    }

    #[cfg(feature = "recursive_snark")]
    fn all_leaf_transcripts_poseidon(&self) -> bool {
        !self.records.is_empty()
            && self.records.iter().all(|record| {
                record
                    .transcript
                    .as_deref()
                    .map(|v| v.trim().eq_ignore_ascii_case("poseidon"))
                    .unwrap_or(false)
            })
    }

    #[cfg(feature = "recursive_snark")]
    fn recursive_default_params_path(&self) -> Option<PathBuf> {
        self.records
            .iter()
            .find_map(|record| record.source.params.clone())
    }

    #[cfg(feature = "recursive_snark")]
    fn is_recursive_snark_artifact_bytes(bytes: &[u8]) -> bool {
        serde_json::from_slice::<Value>(bytes)
            .ok()
            .and_then(|v| {
                v.get("proof_type")
                    .and_then(|p| p.as_str())
                    .map(|s| s.eq_ignore_ascii_case("aggregation_recursive_snark"))
            })
            .unwrap_or(false)
    }

    #[cfg(feature = "recursive_snark")]
    fn build_temp_recursive_artifact_path(tag: &str) -> PathBuf {
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or_default();
        std::env::temp_dir().join(format!(
            "proxyzk_{tag}_{}_{}_{}.json",
            std::process::id(),
            nonce,
            hex::encode(Sha256::digest(tag.as_bytes()))
        ))
    }

    #[cfg(feature = "recursive_snark")]
    fn verify_recursive_snark_artifact_by_replay_file(&self, artifact_path: &Path) -> Result<bool> {
        let params_path = self
            .recursive_default_params_path()
            .ok_or_else(|| anyhow!("full-recursive 回放验证需要 leaf source.params 字段"))?;
        crate::verification::recursive_snark::verify_recursive_snark_artifact_by_replay(
            params_path,
            self.leaf_paths.clone(),
            artifact_path.to_path_buf(),
            self.k,
        )?;
        Ok(true)
    }

    pub fn aggregate_recursive(&self) -> Result<(Vec<u8>, Vec<Fp>)> {
        if self.records.len() < 2 {
            return Err(anyhow!("聚合至少需要两个证明"));
        }

        #[cfg(feature = "recursive_snark")]
        if self.all_leaf_transcripts_poseidon() {
            if let Some(params_path) = self.recursive_default_params_path() {
                let artifact_path = Self::build_temp_recursive_artifact_path("recursive_snark_agg");
                crate::verification::recursive_snark::aggregate_recursive_snark(
                    params_path,
                    self.leaf_paths.clone(),
                    artifact_path.clone(),
                    self.k,
                )
                .with_context(|| "执行 full-recursive(snark-in-snark) 聚合失败")?;
                let bytes = fs::read(&artifact_path).with_context(|| {
                    format!("读取 full-recursive 聚合产物 {:?} 失败", artifact_path)
                })?;
                let _ = fs::remove_file(&artifact_path);
                // 为兼容旧调用方（例如 --prove 父证明），继续返回 Poseidon 叶子树 root 作为聚合输入。
                let compat_root = aggregation_root_from_leaves(&self.leaf_commitments());
                return Ok((bytes, vec![compat_root]));
            } else {
                warn!("⚠️  检测到 poseidon 叶子，但缺少 source.params，回退到 hash-tree 聚合");
            }
        }

        for record in &self.records {
            LeafVerifier::verify(record)
                .with_context(|| format!("叶子 {:?} 验证失败", record.path))?;
        }

        println!("🔄 开始递归聚合 ({} 个证明)...", self.records.len());

        #[cfg(feature = "with_rust_kzg")]
        {
            use crate::kzg::kzg_backend;

            let mut nodes: Vec<NodeData> = self
                .records
                .iter()
                .map(|record| NodeData {
                    value: record.leaf.commitment,
                })
                .collect();
            let leaves: Vec<LeafRecord> = self.records.iter().map(LeafRecord::new).collect();
            let mut layers: Vec<AggregationLayerRecord> = Vec::new();

            // KZG: 常数多项式的开证明（z=1），y 为节点值
            let params = kzg_backend::setup_srs(1 << 12)?; // 4096
            let z = Fp::one();
            let mut node_kzg: Vec<KzgNodeProof> = Vec::new();

            // 先为所有叶子生成承诺 + 单点开证明
            for n in &nodes {
                let poly = [n.value];
                let comm = kzg_backend::commit(&params, &poly)?;
                let open_bytes = kzg_backend::open(&params, &poly, z)?;
                // open 返回 y||proof（我们保存 proof 部分，并显式记录 y）
                let y_hex = fp_to_hex(&n.value);
                let commitment_b64 = base64::encode(&comm);
                // 从 open_bytes 末尾解析 proof；这里直接整体保存为 proof_b64
                let proof_b64 = base64::encode(&open_bytes);
                node_kzg.push(KzgNodeProof {
                    commitment_b64,
                    z_hex: fp_to_hex(&z),
                    y_hex,
                    proof_b64,
                });
            }

            // 递归层次
            let mut current_indices: Vec<usize> = (0..nodes.len()).collect();
            let mut next_index = nodes.len();
            while current_indices.len() > 1 {
                let mut next_level = Vec::new();
                let mut iter = current_indices.chunks(2);
                while let Some(chunk) = iter.next() {
                    if chunk.len() == 2 {
                        let left_idx = chunk[0];
                        let right_idx = chunk[1];
                        let left = nodes[left_idx].clone();
                        let right = nodes[right_idx].clone();
                        let aggregated = compute_parent_value(self.k, &left, &right)?;
                        nodes.push(NodeData { value: aggregated });

                        // 为父节点生成 KZG 证明
                        let poly = [aggregated];
                        let comm = kzg_backend::commit(&params, &poly)?;
                        let open_bytes = kzg_backend::open(&params, &poly, z)?;
                        let commitment_b64 = base64::encode(&comm);
                        let proof_b64 = base64::encode(&open_bytes);
                        node_kzg.push(KzgNodeProof {
                            commitment_b64,
                            z_hex: fp_to_hex(&z),
                            y_hex: fp_to_hex(&aggregated),
                            proof_b64,
                        });

                        layers.push(AggregationLayerRecord {
                            left_index: left_idx,
                            right_index: right_idx,
                            aggregated_hex: fp_to_hex(&aggregated),
                            node_type: default_parent_node_type(),
                        });
                        next_level.push(next_index);
                        next_index += 1;
                    } else {
                        next_level.push(chunk[0]);
                    }
                }
                current_indices = next_level;
            }

            let root = nodes
                .get(current_indices[0])
                .ok_or_else(|| anyhow!("无法获取聚合根"))?
                .value;

            let artifact = AggregatedKZGArtifact {
                status: "aggregated".into(),
                k: self.k,
                srs_path: kzg_backend::default_srs_path(),
                leaves,
                nodes: node_kzg,
                layers,
                root_hex: fp_to_hex(&root),
            };

            let artifact_bytes = serde_json::to_vec_pretty(&artifact)?;
            return Ok((artifact_bytes, vec![root]));
        }

        // 非 KZG 回退：原哈希聚合
        let mut nodes: Vec<NodeData> = self
            .records
            .iter()
            .map(|record| NodeData {
                value: record.leaf.commitment,
            })
            .collect();
        let leaves: Vec<LeafRecord> = self.records.iter().map(LeafRecord::new).collect();
        let mut layers: Vec<AggregationLayerRecord> = Vec::new();

        let mut current_indices: Vec<usize> = (0..nodes.len()).collect();
        let mut next_index = nodes.len();

        while current_indices.len() > 1 {
            let mut next_level = Vec::new();
            let mut iter = current_indices.chunks(2);
            while let Some(chunk) = iter.next() {
                if chunk.len() == 2 {
                    let left_idx = chunk[0];
                    let right_idx = chunk[1];
                    let left = nodes[left_idx].clone();
                    let right = nodes[right_idx].clone();
                    let aggregated = compute_parent_value(self.k, &left, &right)?;
                    nodes.push(NodeData { value: aggregated });
                    layers.push(AggregationLayerRecord {
                        left_index: left_idx,
                        right_index: right_idx,
                        aggregated_hex: fp_to_hex(&aggregated),
                        node_type: default_parent_node_type(),
                    });
                    next_level.push(next_index);
                    next_index += 1;
                } else {
                    next_level.push(chunk[0]);
                }
            }
            current_indices = next_level;
        }

        let root = nodes
            .get(current_indices[0])
            .ok_or_else(|| anyhow!("无法获取聚合根"))?
            .value;

        let artifact = AggregatedProofArtifact {
            status: "aggregated".into(),
            k: self.k,
            leaves,
            layers,
            root_hex: fp_to_hex(&root),
        };

        let artifact_bytes = serde_json::to_vec_pretty(&artifact)?;
        Ok((artifact_bytes, vec![root]))
    }

    pub fn verify_aggregate(&self, artifact_path: &Path) -> Result<bool> {
        #[cfg(feature = "recursive_snark")]
        {
            let bytes = fs::read(artifact_path)
                .with_context(|| format!("读取聚合文件 {:?} 失败", artifact_path))?;
            if Self::is_recursive_snark_artifact_bytes(&bytes) {
                return self.verify_recursive_snark_artifact_by_replay_file(artifact_path);
            }
        }
        let bytes = fs::read(artifact_path)
            .with_context(|| format!("读取聚合文件 {:?} 失败", artifact_path))?;
        self.verify_aggregate_bytes(&bytes)
            .with_context(|| format!("验证聚合文件 {:?} 失败", artifact_path))
    }

    pub fn verify_aggregate_bytes(&self, bytes: &[u8]) -> Result<bool> {
        #[cfg(feature = "recursive_snark")]
        {
            if Self::is_recursive_snark_artifact_bytes(bytes) {
                let artifact_path =
                    Self::build_temp_recursive_artifact_path("recursive_snark_verify");
                fs::write(&artifact_path, bytes).with_context(|| {
                    format!("写入临时 full-recursive 聚合产物 {:?} 失败", artifact_path)
                })?;
                let verify_res =
                    self.verify_recursive_snark_artifact_by_replay_file(&artifact_path);
                let _ = fs::remove_file(&artifact_path);
                return verify_res;
            }
        }

        #[cfg(feature = "with_rust_kzg")]
        {
            // 优先按 KZG 产物解析与校验
            if let Ok(kzg_artifact) = serde_json::from_slice::<AggregatedKZGArtifact>(bytes) {
                // 先校验结构与哈希一致性
                let simple = AggregatedProofArtifact {
                    status: kzg_artifact.status.clone(),
                    k: kzg_artifact.k,
                    leaves: kzg_artifact.leaves.clone(),
                    layers: kzg_artifact.layers.clone(),
                    root_hex: kzg_artifact.root_hex.clone(),
                };
                simple.verify()?;

                // 再用 KZG 逐节点验证 (z=1)
                use crate::kzg::kzg_backend;
                let params = kzg_backend::setup_srs(1 << 12)?;
                let z = Fp::one();
                for node in &kzg_artifact.nodes {
                    let commitment = base64::decode(&node.commitment_b64)
                        .map_err(|e| anyhow!("解析 commitment_b64 失败: {e}"))?;
                    let proof = base64::decode(&node.proof_b64)
                        .map_err(|e| anyhow!("解析 proof_b64 失败: {e}"))?;
                    let y = fp_from_hex(&node.y_hex)?;
                    let ok = kzg_backend::verify(&params, &commitment, z, y, &proof)?;
                    if !ok {
                        return Err(anyhow!("KZG 节点验证失败 (y={})", node.y_hex));
                    }
                }
                return Ok(true);
            }
        }

        // 回退：旧的哈希聚合格式验证
        let artifact: AggregatedProofArtifact =
            serde_json::from_slice(bytes).with_context(|| "解析聚合 JSON 失败")?;
        artifact.verify().map(|_| true)
    }
}

#[derive(Clone, Debug)]
pub struct RecursiveAggregationCircuit {
    pub left: Fp,
    pub right: Fp,
    pub aggregated: Fp,
}

use halo2_proofs::circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value as HaloValue};
use halo2_proofs::plonk::{
    Advice, Circuit as HaloCircuit, Column, ConstraintSystem, ErrorFront as Error, Expression,
    Instance, Selector,
};
use halo2_proofs::poly::Rotation;

#[derive(Clone, Debug)]
pub struct RecursiveAggregationConfig {
    pub left: Column<Advice>,
    pub right: Column<Advice>,
    pub mix: Column<Advice>,
    pub output: Column<Advice>,
    pub instance: Column<Instance>,
    pub selector_mix: Selector,
    pub poseidon_hash_one: PoseidonHashOneConfig,
}

impl RecursiveAggregationConfig {
    pub fn configure(meta: &mut ConstraintSystem<Fp>) -> Self {
        let left = meta.advice_column();
        let right = meta.advice_column();
        let mix = meta.advice_column();
        let output = meta.advice_column();
        let instance = meta.instance_column();
        let selector_mix = meta.selector();
        let poseidon_hash_one = PoseidonHashOneConfig::configure(meta);

        meta.enable_equality(left);
        meta.enable_equality(right);
        meta.enable_equality(mix);
        meta.enable_equality(output);
        meta.enable_equality(instance);

        let beta_const = parent_beta();
        let domain_const = parent_domain();

        meta.create_gate("poseidon_parent_mix", |meta| {
            let s = meta.query_selector(selector_mix);
            let l = meta.query_advice(left, Rotation::cur());
            let r = meta.query_advice(right, Rotation::cur());
            let mix_val = meta.query_advice(mix, Rotation::cur());

            let beta = Expression::Constant(beta_const);
            let domain = Expression::Constant(domain_const);

            let mix_expected = l + beta * r + domain;
            vec![s * (mix_val - mix_expected)]
        });

        Self {
            left,
            right,
            mix,
            output,
            instance,
            selector_mix,
            poseidon_hash_one,
        }
    }
}

impl HaloCircuit<Fp> for RecursiveAggregationCircuit {
    type Config = RecursiveAggregationConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            left: Fp::zero(),
            right: Fp::zero(),
            aggregated: Fp::zero(),
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        RecursiveAggregationConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        let mix_value = parent_mix(self.left, self.right);
        let (mix_cell, agg_cell) = layouter.assign_region(
            || "recursive_agg",
            |mut region| {
                config.selector_mix.enable(&mut region, 0)?;
                region.assign_advice(|| "left", config.left, 0, || HaloValue::known(self.left))?;
                region.assign_advice(
                    || "right",
                    config.right,
                    0,
                    || HaloValue::known(self.right),
                )?;
                let mix_cell =
                    region.assign_advice(|| "mix", config.mix, 0, || HaloValue::known(mix_value))?;
                let agg_cell = region.assign_advice(
                    || "agg_out",
                    config.output,
                    0,
                    || HaloValue::known(self.aggregated),
                )?;
                Ok((mix_cell, agg_cell))
            },
        )?;

        let hash_cell = config
            .poseidon_hash_one
            .assign_hash_one_from_cell_with_value(
                &mut layouter,
                &mix_cell,
                HaloValue::known(mix_value),
            )?;
        layouter.assign_region(
            || "recursive_agg_link_hash_out",
            |mut region| region.constrain_equal(hash_cell.cell(), agg_cell.cell()),
        )?;
        layouter.constrain_instance(agg_cell.cell(), config.instance, 0)?;
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct AggregationRootCircuit {
    pub leaves: Vec<Fp>,
}

impl AggregationRootCircuit {
    pub fn new(leaves: Vec<Fp>) -> Result<Self> {
        if leaves.len() < 2 {
            return Err(anyhow!("聚合电路至少需要 2 个叶子"));
        }
        Ok(Self { leaves })
    }
}

/// 链上友好的“聚合根”电路：
/// - 叶子 commitment 与 root 全部作为 **public instances**（单列，长度 = leaves+1）
/// - 电路内部使用 copy-constraint 将树的中间节点严格链接，避免“只约束每行但不链接跨层”的弱约束风险
///
/// 注意：该电路只证明 “root 是这些 leaf commitments 的聚合结果”，并不在电路内验证 leaf 证明本身。
#[derive(Clone, Debug)]
pub struct AggregationRootOnchainCircuit {
    pub leaves: Vec<Fp>,
}

impl AggregationRootOnchainCircuit {
    pub fn new(leaves: Vec<Fp>) -> Result<Self> {
        if leaves.len() < 2 {
            return Err(anyhow!("聚合电路至少需要 2 个叶子"));
        }
        Ok(Self { leaves })
    }
}

impl HaloCircuit<Fp> for AggregationRootCircuit {
    type Config = RecursiveAggregationConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        let len = self.leaves.len().max(2);
        Self {
            leaves: vec![Fp::zero(); len],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        RecursiveAggregationConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        let leaves = self.leaves.clone();
        let mut root_cell: Option<AssignedCell<Fp, Fp>> = None;
        let mut mix_out_pairs: Vec<(AssignedCell<Fp, Fp>, AssignedCell<Fp, Fp>, Fp)> = Vec::new();
        layouter.assign_region(
            || "aggregation_root",
            |mut region| {
                let mut row = 0usize;
                let mut level = leaves.clone();
                while level.len() > 1 {
                    let mut next_level = Vec::new();
                    for chunk in level.chunks(2) {
                        if chunk.len() == 2 {
                            let left_val = chunk[0];
                            let right_val = chunk[1];
                            config.selector_mix.enable(&mut region, row)?;
                            region.assign_advice(
                                || format!("left_{row}"),
                                config.left,
                                row,
                                || HaloValue::known(left_val),
                            )?;
                            region.assign_advice(
                                || format!("right_{row}"),
                                config.right,
                                row,
                                || HaloValue::known(right_val),
                            )?;
                            let mix_val = parent_mix(left_val, right_val);
                            let mix_cell = region.assign_advice(
                                || format!("mix_{row}"),
                                config.mix,
                                row,
                                || HaloValue::known(mix_val),
                            )?;
                            let out_val = poseidon_parent_value(&left_val, &right_val);
                            let out_cell = region.assign_advice(
                                || format!("out_{row}"),
                                config.output,
                                row,
                                || HaloValue::known(out_val),
                            )?;
                            mix_out_pairs.push((mix_cell, out_cell.clone(), mix_val));
                            root_cell = Some(out_cell.clone());
                            next_level.push(out_val);
                            row += 1;
                        } else {
                            next_level.push(chunk[0]);
                        }
                    }
                    level = next_level;
                }
                Ok(())
            },
        )?;

        for (mix_cell, out_cell, mix_val) in &mix_out_pairs {
            let hash_cell = config
                .poseidon_hash_one
                .assign_hash_one_from_cell_with_value(
                    &mut layouter,
                    mix_cell,
                    HaloValue::known(*mix_val),
                )?;
            layouter.assign_region(
                || "aggregation_root_link_hash_out",
                |mut region| region.constrain_equal(hash_cell.cell(), out_cell.cell()),
            )?;
        }

        let assigned_root = root_cell.clone().ok_or(Error::Synthesis)?;

        layouter.constrain_instance(assigned_root.cell(), config.instance, 0)?;
        Ok(())
    }
}

impl HaloCircuit<Fp> for AggregationRootOnchainCircuit {
    type Config = RecursiveAggregationConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        let len = self.leaves.len().max(2);
        Self {
            leaves: vec![Fp::zero(); len],
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        RecursiveAggregationConfig::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        let leaf_values = self.leaves.clone();
        if leaf_values.len() < 2 {
            return Err(Error::Synthesis);
        }

        let mut assigned_root: Option<AssignedCell<Fp, Fp>> = None;
        let mut mix_out_pairs: Vec<(AssignedCell<Fp, Fp>, AssignedCell<Fp, Fp>, Fp)> = Vec::new();

        layouter.assign_region(
            || "aggregation_root_onchain",
            |mut region| {
                let mut row = 0usize;

                // 1) 叶子作为 public instances（instance[0..leaves)）
                let mut level_cells: Vec<AssignedCell<Fp, Fp>> =
                    Vec::with_capacity(leaf_values.len());
                for idx in 0..leaf_values.len() {
                    // Load the leaf directly from the instance column into a dedicated advice
                    // column. Keep `output` reserved for computed parent nodes / root binding.
                    let leaf_cell = region.assign_advice_from_instance(
                        || format!("leaf_{idx}"),
                        config.instance,
                        idx,
                        config.left,
                        row,
                    )?;
                    level_cells.push(leaf_cell);
                    row += 1;
                }
                let mut level_values = leaf_values.clone();

                // 2) 构建聚合树：每次把两两合并成父节点；carry 直接复用同一个 cell（从而天然强链接）。
                while level_cells.len() > 1 {
                    let mut next_level_cells: Vec<AssignedCell<Fp, Fp>> = Vec::new();
                    let mut next_level_values: Vec<Fp> = Vec::new();
                    for pair_idx in (0..level_cells.len()).step_by(2) {
                        if pair_idx + 1 < level_cells.len() {
                            config.selector_mix.enable(&mut region, row)?;

                            let left = level_cells[pair_idx].copy_advice(
                                || format!("left_{row}"),
                                &mut region,
                                config.left,
                                row,
                            )?;
                            let right = level_cells[pair_idx + 1].copy_advice(
                                || format!("right_{row}"),
                                &mut region,
                                config.right,
                                row,
                            )?;

                            let left_value = level_values[pair_idx];
                            let right_value = level_values[pair_idx + 1];
                            let mix_value = parent_mix(left_value, right_value);
                            let mix_cell = region.assign_advice(
                                || format!("mix_{row}"),
                                config.mix,
                                row,
                                || HaloValue::known(mix_value),
                            )?;

                            let out_value = poseidon_parent_value(&left_value, &right_value);
                            let out_cell = region.assign_advice(
                                || format!("out_{row}"),
                                config.output,
                                row,
                                || HaloValue::known(out_value),
                            )?;
                            mix_out_pairs.push((mix_cell, out_cell.clone(), mix_value));
                            next_level_cells.push(out_cell);
                            next_level_values.push(out_value);
                            row += 1;
                        } else {
                            next_level_cells.push(level_cells[pair_idx].clone());
                            next_level_values.push(level_values[pair_idx]);
                        }
                    }
                    level_cells = next_level_cells;
                    level_values = next_level_values;
                }

                // 3) root 作为最后一个 public instance（instance[leaves]）
                let computed_root = level_cells.first().cloned().ok_or(Error::Synthesis)?;
                let root_pub = region.assign_advice_from_instance(
                    || "root_pub",
                    config.instance,
                    leaf_values.len(),
                    config.output,
                    row,
                )?;
                region.constrain_equal(computed_root.cell(), root_pub.cell())?;
                assigned_root = Some(root_pub);
                Ok(())
            },
        )?;

        for (mix_cell, out_cell, mix_hint) in &mix_out_pairs {
            let hash_cell = config
                .poseidon_hash_one
                .assign_hash_one_from_cell_with_value(
                    &mut layouter,
                    mix_cell,
                    HaloValue::known(*mix_hint),
                )?;
            layouter.assign_region(
                || "aggregation_root_onchain_link_hash_out",
                |mut region| region.constrain_equal(hash_cell.cell(), out_cell.cell()),
            )?;
        }

        let _ = assigned_root;
        Ok(())
    }
}

fn compute_parent_value(k: u32, left: &NodeData, right: &NodeData) -> Result<Fp> {
    let aggregated = poseidon_parent_value(&left.value, &right.value);
    let circuit = RecursiveAggregationCircuit {
        left: left.value,
        right: right.value,
        aggregated,
    };
    let public_inputs = vec![vec![aggregated]];
    let prover = MockProver::run(k, &circuit, public_inputs)
        .map_err(|e| anyhow!("构建递归聚合电路失败: {:?}", e))?;
    prover
        .verify()
        .map_err(|e| anyhow!("递归聚合电路验证失败: {:?}", e))?;
    Ok(aggregated)
}

fn fp_from_hex(hex_str: &str) -> Result<Fp> {
    let bytes =
        hex::decode(hex_str).with_context(|| format!("解析十六进制字段失败: {}", hex_str))?;
    if bytes.len() > 32 {
        return Err(anyhow!("十六进制长度超过 32 字节: {}", hex_str.len()));
    }
    let mut arr = [0u8; 32];
    arr[..bytes.len()].copy_from_slice(&bytes);
    let fp = Fp::from_bytes(&arr.into());
    if bool::from(fp.is_some()) {
        Ok(fp.unwrap())
    } else {
        Err(anyhow!("无法转换十六进制为有限域元素: {}", hex_str))
    }
}

fn hash_bytes_to_fp(bytes: &[u8]) -> Fp {
    let digest = Sha256::digest(bytes);
    digest_to_fp(&digest)
}

fn hash_inputs_to_fp(inputs: &[Fp]) -> Fp {
    let mut hasher = Sha256::new();
    for input in inputs {
        hasher.update(input.to_repr().as_ref());
    }
    let digest = hasher.finalize();
    digest_to_fp(&digest)
}

fn hash_file_digest(path: &Path) -> Result<(String, Fp)> {
    let data = fs::read(path).with_context(|| format!("读取 witness 文件 {:?} 失败", path))?;
    let digest = Sha256::digest(&data);
    let hex = hex::encode(&digest);
    let fp = digest_to_fp(&digest);
    Ok((hex, fp))
}

fn default_parent_node_type() -> String {
    "poseidon_parent".to_string()
}

fn hash_leaf_metadata(
    proof_type: &str,
    circuit_variant: Option<&str>,
    vk_hash_hex: Option<&str>,
    params_k: Option<u32>,
    witness_digest: Option<&Fp>,
) -> Fp {
    let string_to_fp = |text: &str| {
        let digest = Sha256::digest(text.as_bytes());
        digest_to_fp(&digest)
    };
    let proof_type_fp = string_to_fp(proof_type);
    let variant_fp = circuit_variant.map(string_to_fp).unwrap_or_else(Fp::zero);
    let vk_fp = vk_hash_hex.map(string_to_fp).unwrap_or_else(Fp::zero);
    let params_fp = Fp::from(params_k.unwrap_or_default() as u64);
    let witness_fp = witness_digest.copied().unwrap_or_else(Fp::zero);
    poseidon_hash_with_domain(
        PoseidonDomain::MetadataHash,
        &[proof_type_fp, variant_fp, vk_fp, params_fp, witness_fp],
    )
}

fn poseidon_leaf_commitment(inputs: &[Fp]) -> Fp {
    poseidon_hash_with_domain(PoseidonDomain::ProofLeafHash, inputs)
}

fn digest_to_fp(seed: &[u8]) -> Fp {
    let mut counter: u32 = 0;
    loop {
        let mut hasher = Sha256::new();
        hasher.update(seed);
        hasher.update(counter.to_le_bytes());
        let digest = hasher.finalize();
        let mut arr = [0u8; 32];
        arr.copy_from_slice(&digest[..32]);
        if let Some(value) = Option::<Fp>::from(Fp::from_bytes(&arr.into())) {
            return value;
        }
        counter = counter.wrapping_add(1);
    }
}

fn fp_to_hex(value: &Fp) -> String {
    hex::encode(value.to_repr().as_ref())
}

fn poseidon_parent_value(left: &Fp, right: &Fp) -> Fp {
    poseidon_hash_one_compatible(parent_mix(*left, *right))
}

/// Computes the on-chain aggregation root for the given `leaves`, using the exact same
/// carry/merge rule as `AggregationRootOnchainCircuit`:
/// - pairwise merge with `poseidon_parent_value`
/// - if a level has an odd count, carry the last leaf to the next level unchanged
pub(crate) fn aggregation_root_from_leaves(leaves: &[Fp]) -> Fp {
    if leaves.is_empty() {
        return Fp::zero();
    }
    let mut level = leaves.to_vec();
    while level.len() > 1 {
        let mut next_level = Vec::new();
        for chunk in level.chunks(2) {
            if chunk.len() == 2 {
                next_level.push(poseidon_parent_value(&chunk[0], &chunk[1]));
            } else {
                next_level.push(chunk[0]);
            }
        }
        level = next_level;
    }
    level[0]
}

fn parent_mix(left: Fp, right: Fp) -> Fp {
    left + parent_beta() * right + parent_domain()
}

fn parent_beta() -> Fp {
    Fp::from(7u64)
}

fn parent_domain() -> Fp {
    Fp::from(2u64)
}

fn leaf_domain() -> Fp {
    Fp::from(1u64)
}

fn derive_gradients(
    weights_before: &[Fp],
    weights_after: &[Fp],
    learning_rate: Fp,
) -> Result<Vec<Fp>> {
    if weights_before.len() != weights_after.len() {
        return Err(anyhow!(
            "权重长度不一致: before={}, after={}",
            weights_before.len(),
            weights_after.len()
        ));
    }
    let lr_inv = Option::<Fp>::from(learning_rate.invert())
        .ok_or_else(|| anyhow!("学习率在有限域中不可逆，请确认 learning_rate ≠ 0"))?;
    let derived = weights_before
        .iter()
        .zip(weights_after.iter())
        .map(|(wb, wa)| (*wb - *wa) * lr_inv)
        .collect::<Vec<Fp>>();
    let recomposed: Vec<Fp> = weights_before
        .iter()
        .zip(derived.iter())
        .map(|(wb, grad)| *wb - learning_rate * *grad)
        .collect();
    if recomposed != weights_after {
        return Err(anyhow!(
            "weights_new 与计算结果不一致，请确认输入数据采用相同的小数编码"
        ));
    }
    Ok(derived)
}

fn load_training_witness_file(path: &Path) -> Result<Arc<TrainingWitness>> {
    cached_training_witness(path)
}

fn load_lookup_meta_hint(
    witness_path: &Path,
    explicit: Option<&PathBuf>,
) -> Result<Option<Arc<LookupTableMeta>>> {
    if let Some(path) = explicit {
        return cached_lookup_meta(path).map(Some);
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
                return cached_lookup_meta(&candidate).map(Some);
            }
        }
    }
    Ok(None)
}

fn load_optional_json(path: Option<&PathBuf>) -> Result<Option<Value>> {
    if let Some(p) = path {
        if !p.exists() {
            warn!("⚠️  提供的 JSON 文件不存在: {:?}", p);
            return Ok(None);
        }
        cached_json(p).map(Some)
    } else {
        Ok(None)
    }
}

fn build_relu_table_for_inference_witness(witness: &InferenceWitness) -> Result<Option<ReluTable>> {
    if witness.relu_layers.is_empty() {
        return Ok(None);
    }

    if let Some(meta_path) = &witness.lookup_meta {
        let meta_arc = cached_lookup_meta(meta_path)?;
        let meta = meta_arc.as_ref();
        if let Some(rel_path) = meta.relu_lut.as_deref() {
            let resolved = resolve_relative_file(meta_path, rel_path);
            let table = ReluTable::from_file(&resolved)
                .map_err(|e| anyhow!("读取 ReLU 查表文件 {:?} 失败: {}", resolved, e))?;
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
            return Ok(Some(ReluTable::new(meta.min_input..=meta.max_input, scale)));
        }
    }

    derive_relu_table_from_layers(witness)
}

fn derive_relu_table_from_layers(witness: &InferenceWitness) -> Result<Option<ReluTable>> {
    if witness.relu_layers.is_empty() {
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
    if min_val > max_val {
        return Ok(None);
    }
    const MAX_RANGE: i64 = 200_000;
    if max_val - min_val > MAX_RANGE {
        return Err(anyhow!(
            "ReLU 输入范围过大 ({}..={})，请通过 lookup_meta 提供查表文件",
            min_val,
            max_val
        ));
    }
    Ok(Some(ReluTable::new(min_val..=max_val, 1)))
}

fn build_softmax_table_for_inference_witness(
    witness: &InferenceWitness,
) -> Result<Option<SoftmaxTable>> {
    if witness.softmax_layers.is_empty() {
        return Ok(None);
    }
    let meta_path = witness
        .lookup_meta
        .as_ref()
        .ok_or_else(|| anyhow!("Softmax 层需要提供 lookup_meta 文件"))?;
    let meta_arc = cached_lookup_meta(meta_path)?;
    let meta = meta_arc.as_ref();
    if let Some(lut_path) = meta.softmax_lut.as_deref() {
        let resolved = resolve_relative_file(meta_path, lut_path);
        let table = SoftmaxTable::from_file(&resolved)
            .map_err(|e| anyhow!("读取 Softmax 查表文件 {:?} 失败: {}", resolved, e))?;
        return Ok(Some(table));
    }
    if let Some(spec) = meta.softmax_lookup.as_ref() {
        let input_scale = spec.input_scale.max(1) as u32;
        let exp_scale = spec.exp_scale.max(1) as u32;
        let start = spec.range[0];
        let end = spec.range[1];
        return Ok(Some(SoftmaxTable::new(start..=end, input_scale, exp_scale)));
    }
    Err(anyhow!(
        "lookup_meta {:?} 未包含 softmax_lut / softmax_lookup 字段",
        meta_path
    ))
}

fn resolve_relative_file(base: &Path, child: &str) -> PathBuf {
    let candidate = PathBuf::from(child);
    if candidate.is_absolute() {
        candidate
    } else {
        base.parent()
            .map(|p| p.join(&candidate))
            .unwrap_or(candidate)
    }
}

static LEAF_CACHE: Lazy<Mutex<LeafResourceCache>> =
    Lazy::new(|| Mutex::new(LeafResourceCache::default()));

#[derive(Default)]
struct LeafResourceCache {
    json: HashMap<PathBuf, Value>,
    training_witness: HashMap<PathBuf, Arc<TrainingWitness>>,
    lookup_meta: HashMap<PathBuf, Arc<LookupTableMeta>>,
}

impl LeafResourceCache {
    #[allow(dead_code)]
    fn clear(&mut self) {
        self.json.clear();
        self.training_witness.clear();
        self.lookup_meta.clear();
    }
}

fn fp_array_from_cached(path: &Path, key: &str) -> Result<Vec<Fp>> {
    let json = cached_json(path)?;
    read_fp_array(&json, key)
}

fn load_gradient_record_from_path(
    path: &Path,
) -> Result<crate::utils::json_utils::GradientFileRecord> {
    load_gradient_record_from_file(path)
}

fn cached_json(path: &Path) -> Result<Value> {
    {
        let cache = LEAF_CACHE.lock().unwrap();
        if let Some(val) = cache.json.get(path) {
            return Ok(val.clone());
        }
    }
    let value = read_json_file(path)?;
    let mut cache = LEAF_CACHE.lock().unwrap();
    cache.json.insert(path.to_path_buf(), value.clone());
    Ok(value)
}

fn cached_training_witness(path: &Path) -> Result<Arc<TrainingWitness>> {
    {
        let cache = LEAF_CACHE.lock().unwrap();
        if let Some(entry) = cache.training_witness.get(path) {
            return Ok(entry.clone());
        }
    }
    let content =
        fs::read_to_string(path).with_context(|| format!("读取训练 witness {:?} 失败", path))?;
    let witness: TrainingWitness = serde_json::from_str(&content)
        .with_context(|| format!("解析训练 witness JSON {:?} 失败", path))?;
    let arc = Arc::new(witness);
    let mut cache = LEAF_CACHE.lock().unwrap();
    cache
        .training_witness
        .insert(path.to_path_buf(), arc.clone());
    Ok(arc)
}

fn cached_lookup_meta(path: &Path) -> Result<Arc<LookupTableMeta>> {
    {
        let cache = LEAF_CACHE.lock().unwrap();
        if let Some(entry) = cache.lookup_meta.get(path) {
            return Ok(entry.clone());
        }
    }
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
    let arc = Arc::new(meta);
    let mut cache = LEAF_CACHE.lock().unwrap();
    cache.lookup_meta.insert(path.to_path_buf(), arc.clone());
    Ok(arc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuits::proofs::{inference::InferenceCircuit, prover::ProofGenerator};
    use halo2curves::bn256::Fr as Fp;
    use hex;
    use serde_json::{json, Value};
    use std::fs;
    use tempfile::tempdir;

    fn dummy_record(variant: &str) -> ProofRecord {
        ProofRecord {
            path: PathBuf::from("dummy.proof"),
            proof_type: variant.to_string(),
            transcript: None,
            proof_hex: String::new(),
            proof_bytes: Vec::new(),
            public_inputs_hex: Vec::new(),
            public_inputs: Vec::new(),
            leaf: LeafCommitmentData {
                proof_hash: Fp::zero(),
                input_hash: Fp::zero(),
                metadata_hash: Fp::zero(),
                witness_digest: None,
                commitment: Fp::zero(),
            },
            witness_digest_hex: None,
            vk_hash_hex: None,
            fixed_weights: None,
            weights_digest_hex: None,
            params_k: Some(17),
            circuit_variant: Some(variant.to_string()),
            source: ProofSourcePaths::default(),
            raw: Value::Null,
        }
    }

    #[test]
    fn detect_inference_basic_variant() {
        let record = dummy_record("inference_basic");
        assert!(matches!(
            LeafCircuitKind::detect(&record),
            Some(LeafCircuitKind::InferenceBasic)
        ));
    }

    #[test]
    fn inference_basic_missing_witness_errors() {
        let record = dummy_record("inference_basic");
        let err = LeafVerifier::verify(&record).expect_err("should require witness");
        assert!(err
            .to_string()
            .contains("inference_basic 证明缺少 witness 路径"));
    }

    #[test]
    fn inference_basic_leaf_verifier_success() {
        LEAF_CACHE.lock().unwrap().clear();
        let dir = tempdir().unwrap();
        let params_path = dir.path().join("params.bin");
        let witness_path = dir.path().join("witness.json");
        let witness_json = json!({
            "inputs": [1, 2],
            "outputs": [1, 2]
        });
        fs::write(
            &witness_path,
            serde_json::to_vec_pretty(&witness_json).unwrap(),
        )
        .unwrap();

        let mut generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(8);
        generator.trusted_setup(&params_path).unwrap();
        let circuit = InferenceCircuit {
            inputs: vec![Fp::from(1u64), Fp::from(2u64)],
            outputs: vec![Fp::from(1u64), Fp::from(2u64)],
        };
        let keypair = generator.prepare_keypair(&circuit).unwrap();
        let proof = generator.create_proof(&keypair, circuit, &[]).unwrap();
        let proof_hex = hex::encode(&proof);
        let vk_hash = ProofGenerator::<InferenceCircuit>::vk_hash_hex(&keypair.vk);

        let proof_path = dir.path().join("inference_basic.proof");
        let artifact = json!({
            "status": "generated",
            "proof_type": "inference_basic",
            "circuit_variant": "inference_basic",
            "params_k": generator.params_k(),
            "vk_hash_hex": vk_hash,
            "proof_hex": proof_hex,
            "public_inputs_hex": Vec::<String>::new(),
            "source": {
                "params": params_path.to_string_lossy(),
                "witness": witness_path.to_string_lossy()
            }
        });
        fs::write(&proof_path, serde_json::to_vec_pretty(&artifact).unwrap()).unwrap();

        let record = ProofRecord::from_file(&proof_path).unwrap();
        LeafVerifier::verify(&record).unwrap();
        LeafVerifier::verify(&record).unwrap();
    }

    #[test]
    fn recursive_parent_poseidon_hash_matches_circuit() {
        let pairs = [
            (Fp::from(1u64), Fp::from(2u64)),
            (Fp::from(123u64), Fp::from(456u64)),
            (Fp::from(999_999u64), Fp::from(42u64)),
        ];

        for (left, right) in pairs {
            let aggregated = poseidon_parent_value(&left, &right);
            let circuit = RecursiveAggregationCircuit {
                left,
                right,
                aggregated,
            };
            let prover = MockProver::run(17, &circuit, vec![vec![aggregated]])
                .expect("构建递归父电路 MockProver 失败");
            prover.verify().expect("递归父电路约束不满足");
        }
    }

    #[test]
    fn aggregation_root_parent_proof_generation_works() {
        let dir = tempdir().unwrap();
        let params_path = dir.path().join("params.bin");
        let leaves = vec![Fp::from(11u64), Fp::from(29u64)];
        let root = aggregation_root_from_leaves(&leaves);
        let circuit = AggregationRootCircuit::new(leaves.clone()).unwrap();

        let mut generator: ProofGenerator<AggregationRootCircuit> = ProofGenerator::new(17);
        generator.trusted_setup(&params_path).unwrap();
        let mock_ok = generator
            .verify_circuit(&circuit, vec![vec![root]])
            .expect("MockProver 运行失败");
        assert!(mock_ok, "AggregationRootCircuit MockProver 验证失败");
        let keypair = generator.prepare_keypair(&circuit).unwrap();
        let public_inputs = vec![vec![root]];
        let proof = generator
            .create_proof(&keypair, circuit, &public_inputs)
            .unwrap();
        generator
            .verify_with_vk(&keypair, &proof, &public_inputs)
            .unwrap();
    }
}
