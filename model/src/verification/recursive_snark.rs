use anyhow::{anyhow, Context, Result};
use base64::Engine as _;
use halo2_proofs::{
    arithmetic::Field,
    circuit::{Layouter, SimpleFloorPlanner},
    halo2curves::bn256::{Bn256, Fr as Fp},
    plonk::{Circuit, ConstraintSystem, ErrorFront as Error},
    poly::kzg::commitment::ParamsKZG,
};
use halo2_wrong_ecc::maingate::{MainGateInstructions, RangeInstructions};
use halo2curves::ff::PrimeField;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use snark_verifier::system::halo2::{compile, Config as SnarkVerifierConfig};
use snark_verifier_sdk::halo2::aggregation::{
    AccumulationSchemeSDK, AggregationCircuit, AggregationConfig,
};
use snark_verifier_sdk::halo2::gen_snark_shplonk;
use snark_verifier_sdk::{gen_pk, CircuitExt, Snark, LIMBS, SHPLONK};
use std::collections::BTreeSet;
use std::fs;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::circuits::aggregation::recursive_zk::{
    validate_training_optimizer_dp_semantics, verify_training_round_trace_binding, ProofRecord,
};
use crate::circuits::proofs::dp::{
    dp_prf_trace_from_seed, DPCircuit, DP_PRF_ALPHA, DP_PRF_BETA, DP_PRF_MODULUS, DP_PRF_SHIFT,
};
use crate::circuits::proofs::inference::InferenceCircuit;
use crate::circuits::proofs::inference_enhanced::{
    poseidon_hash_outputs, InferenceEnhancedCircuit,
};
use crate::circuits::proofs::mutual_learning::MutualLearningCircuit;
use crate::circuits::proofs::prover::ProofGenerator;
use crate::circuits::proofs::training_enhanced::{
    build_optimizer_dp_witness_from_trace, ForwardWitness, TrainingEnhancedCircuit,
};
use crate::utils::fixed_weights::{
    fixed_weights_binding_mode, fixed_weights_enabled_mutual, fixed_weights_enabled_training,
    FixedWeightsBindingMode,
};
use crate::utils::forward::LayerTilePlan;
use crate::utils::helpers::fp_to_float;
use crate::utils::inference_witness::{InferenceWitness, StageChunk, StageTileBinding};
use crate::utils::json_utils::{
    f64_to_fp, json_value_to_f64, load_gradient_record_from_file, read_f64_array, read_fp_array,
    read_json_file,
};
use crate::utils::lookup::{RangeSpec, ReluTable, SoftmaxTable};
use crate::utils::witness::{LookupTableMeta, TrainingWitness};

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

#[derive(Clone)]
struct RecursiveVerifierCircuit<AS>
where
    AS: AccumulationSchemeSDK,
{
    inner: AggregationCircuit<AS>,
    instances: Vec<Fp>,
    _as: PhantomData<AS>,
}

impl<AS> RecursiveVerifierCircuit<AS>
where
    AS: AccumulationSchemeSDK,
{
    fn new(params: &ParamsKZG<Bn256>, snarks: Vec<Snark>) -> Self {
        let child_instances_flat = flatten_child_instances(&snarks);
        let inner = AggregationCircuit::<AS>::new(params, snarks);
        let mut instances = inner.instance().to_vec();
        instances.extend(child_instances_flat);
        Self {
            inner,
            instances,
            _as: PhantomData,
        }
    }
}

impl<AS> Circuit<Fp> for RecursiveVerifierCircuit<AS>
where
    AS: AccumulationSchemeSDK,
{
    type Config = AggregationConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self {
            inner: self.inner.without_witnesses(),
            instances: vec![Fp::zero(); self.instances.len()],
            _as: PhantomData,
        }
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        <AggregationCircuit<AS> as Circuit<Fp>>::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        let main_gate = config.main_gate();
        let range_chip = config.range_chip();
        range_chip.load_table(&mut layouter)?;

        let (accumulator_limbs, prev_instances) =
            self.inner.aggregation_region(config, &mut layouter)?;

        let mut row = 0usize;
        for limb in accumulator_limbs {
            main_gate.expose_public(layouter.namespace(|| ""), limb, row)?;
            row += 1;
        }
        for cell in prev_instances.into_iter().flatten() {
            main_gate.expose_public(layouter.namespace(|| ""), cell, row)?;
            row += 1;
        }
        if row != self.instances.len() {
            return Err(Error::Synthesis);
        }
        Ok(())
    }
}

impl<AS> CircuitExt<Fp> for RecursiveVerifierCircuit<AS>
where
    AS: AccumulationSchemeSDK,
{
    fn instances(&self) -> Vec<Vec<Fp>> {
        vec![self.instances.clone()]
    }

    fn accumulator_indices() -> Option<Vec<(usize, usize)>> {
        Some((0..(4 * LIMBS)).map(|idx| (0usize, idx)).collect())
    }
}

#[derive(Clone)]
struct Node {
    snark: Snark,
    covered_leaf_count: usize,
}

#[derive(Serialize)]
pub struct RecursiveLevelInfo {
    pub level: usize,
    pub node_kind: String,
    pub input_nodes: usize,
    pub output_nodes: usize,
}

#[derive(Serialize)]
pub struct RecursiveSnarkAggregationArtifact {
    pub status: &'static str,
    pub proof_type: &'static str,
    pub transcript: &'static str,
    pub aggregation_mode: &'static str,
    pub params: String,
    pub params_k: u32,
    pub leaves: usize,
    pub leaf_paths: Vec<String>,
    pub leaf_vk_hash_hex: Vec<String>,
    pub public_input_binding: String,
    pub levels: Vec<RecursiveLevelInfo>,
    pub root_covering_leaves: usize,
    pub root_proof_hex: String,
    pub root_public_inputs_hex: Vec<String>,
    pub root_proof_sha256_hex: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root_snark_b64: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecursiveReplayVerifyMetrics {
    pub leaves: usize,
    pub leaf_replay_time_ms: u128,
    pub tree_replay_time_ms: u128,
    pub root_verify_time_ms: u128,
    pub total_time_ms: u128,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecursiveLeafKind {
    InferenceBasic,
    TrainingEnhanced,
    InferenceEnhancedStage,
    InferenceEnhanced,
    MutualBasic,
    MutualEnhanced,
    Dp,
}

impl RecursiveLeafKind {
    fn detect(record: &ProofRecord) -> Option<Self> {
        let variant = record
            .circuit_variant
            .as_deref()
            .map(|v| v.trim().to_ascii_lowercase());
        let proof_type = record.proof_type.trim().to_ascii_lowercase();

        match variant.as_deref() {
            Some("inference_basic") => Some(Self::InferenceBasic),
            Some("training_enhanced") | Some("training_enhanced_stage") => {
                Some(Self::TrainingEnhanced)
            }
            Some("inference_enhanced_stage") => Some(Self::InferenceEnhancedStage),
            Some("inference_enhanced") => Some(Self::InferenceEnhanced),
            Some("mutual_basic") => Some(Self::MutualBasic),
            Some("mutual_enhanced") => Some(Self::MutualEnhanced),
            Some("dp") | Some("dp_enhanced") => Some(Self::Dp),
            _ => match proof_type.as_str() {
                "inference_basic" => Some(Self::InferenceBasic),
                "training" | "training_stage" => Some(Self::TrainingEnhanced),
                "inference_stage" | "inference_stage_batch" => Some(Self::InferenceEnhancedStage),
                "inference_enhanced" => Some(Self::InferenceEnhanced),
                "mutual" => Some(Self::MutualBasic),
                "dp" | "dp_enhanced" => Some(Self::Dp),
                _ => None,
            },
        }
    }
}

#[derive(Deserialize)]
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

fn fp_to_hex(value: &Fp) -> String {
    hex::encode(value.to_repr().as_ref())
}

fn fp_from_hex(raw: &str) -> Result<Fp> {
    let trimmed = raw.trim().trim_start_matches("0x");
    let bytes = hex::decode(trimmed).with_context(|| format!("解析 Fp hex 失败: {raw}"))?;
    let mut repr = <Fp as PrimeField>::Repr::default();
    let repr_len = repr.as_ref().len();
    if bytes.len() > repr_len {
        return Err(anyhow!(
            "Fp hex 字节长度超限: got={}, max={}",
            bytes.len(),
            repr_len
        ));
    }
    let mut padded = vec![0u8; repr_len];
    padded[repr_len - bytes.len()..].copy_from_slice(&bytes);
    repr.as_mut().copy_from_slice(&padded);
    Option::<Fp>::from(Fp::from_repr(repr)).ok_or_else(|| anyhow!("非法有限域元素编码: {raw}"))
}

fn flatten_child_instances(snarks: &[Snark]) -> Vec<Fp> {
    snarks
        .iter()
        .flat_map(|snark| snark.instances.iter().flat_map(|col| col.iter().copied()))
        .collect()
}

fn source_path_from_raw(record: &ProofRecord, key: &str) -> Option<PathBuf> {
    let source = record.raw.get("source")?.as_object()?;
    let raw = source.get(key)?.as_str()?.trim();
    if raw.is_empty() {
        return None;
    }
    let path = PathBuf::from(raw);
    if path.is_absolute() {
        Some(path)
    } else {
        Some(
            record
                .path
                .parent()
                .unwrap_or_else(|| Path::new(""))
                .join(path),
        )
    }
}

fn resolve_leaf_params_path(record: &ProofRecord, fallback: &Path) -> PathBuf {
    record
        .source
        .params
        .clone()
        .or_else(|| source_path_from_raw(record, "params"))
        .unwrap_or_else(|| fallback.to_path_buf())
}

fn ensure_poseidon_transcript(record: &ProofRecord) -> Result<()> {
    match record.transcript.as_deref() {
        Some(raw) if raw.eq_ignore_ascii_case("poseidon") => Ok(()),
        Some(raw) => Err(anyhow!(
            "完整递归模式要求 leaf transcript=poseidon；proof={:?}, transcript={raw}",
            record.path
        )),
        None => Err(anyhow!(
            "完整递归模式要求 leaf proof 写入 transcript 字段（且为 poseidon）；proof={:?}",
            record.path
        )),
    }
}

fn leaf_cache_key(params_path: &Path, variant: &str, shape: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(variant.as_bytes());
    hasher.update([0u8]);
    hasher.update(shape.as_bytes());
    hasher.update([0u8]);
    hasher.update(params_path.to_string_lossy().as_bytes());
    format!("recursive-snark::leaf::{}", hex::encode(hasher.finalize()))
}

fn check_vk_hash<C: Circuit<Fp>>(
    record: &ProofRecord,
    vk: &halo2_proofs::plonk::VerifyingKey<halo2curves::bn256::G1Affine>,
) -> Result<String> {
    let actual = ProofGenerator::<C>::vk_hash_hex(vk);
    if let Some(expected) = &record.vk_hash_hex {
        if expected != &actual {
            return Err(anyhow!(
                "leaf VK 哈希不匹配: proof={:?}, expected={expected}, actual={actual}",
                record.path
            ));
        }
    }
    Ok(actual)
}

fn verify_and_wrap_leaf<C>(
    record: &ProofRecord,
    generator: &mut ProofGenerator<C>,
    circuit: C,
    public_inputs: Vec<Vec<Fp>>,
    cache_key: String,
) -> Result<(Snark, String)>
where
    C: Circuit<Fp> + Clone,
{
    let (keypair, _) = generator
        .prepare_keypair_cached(&circuit, cache_key)
        .with_context(|| format!("准备 leaf VK/PK 失败: {:?}", record.path))?;
    generator
        .verify_with_vk(keypair.as_ref(), &record.proof_bytes, &public_inputs)
        .with_context(|| format!("leaf 密码学验证失败: {:?}", record.path))?;
    let actual_vk_hash = check_vk_hash::<C>(record, &keypair.vk)?;
    let protocol = {
        let params = generator.params()?;
        let num_instance = public_inputs.iter().map(Vec::len).collect::<Vec<_>>();
        compile(
            params,
            &keypair.vk,
            SnarkVerifierConfig::kzg().with_num_instance(num_instance),
        )
    };
    Ok((
        Snark::new(protocol, public_inputs, record.proof_bytes.clone()),
        actual_vk_hash,
    ))
}

fn load_training_witness(path: &Path) -> Result<TrainingWitness> {
    let json =
        read_json_file(path).with_context(|| format!("读取 training_witness {:?} 失败", path))?;
    serde_json::from_value(json).with_context(|| format!("解析 training_witness {:?} 失败", path))
}

fn read_lookup_meta(path: &Path) -> Result<LookupTableMeta> {
    let json = read_json_file(path).with_context(|| format!("读取 lookup_meta {:?} 失败", path))?;
    serde_json::from_value(json).with_context(|| format!("解析 lookup_meta {:?} 失败", path))
}

fn load_lookup_meta_hint(
    witness_path: &Path,
    explicit: Option<PathBuf>,
) -> Result<Option<LookupTableMeta>> {
    if let Some(path) = explicit {
        return read_lookup_meta(&path).map(Some);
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
                return read_lookup_meta(&candidate).map(Some);
            }
        }
    }
    Ok(None)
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

fn digest_fp_values_hex<'a>(values: impl Iterator<Item = &'a Fp>) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_repr().as_ref());
    }
    hex::encode(hasher.finalize())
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

fn load_leaf_snark_inference_basic(
    record: &ProofRecord,
    params_path: &Path,
    params_k: u32,
) -> Result<(Snark, String)> {
    let witness_path = record
        .source
        .witness
        .clone()
        .or_else(|| source_path_from_raw(record, "witness"))
        .or_else(|| source_path_from_raw(record, "verifier_witness"))
        .ok_or_else(|| anyhow!("inference_basic 缺少 witness 路径: {:?}", record.path))?;

    let witness_json = read_json_file(&witness_path)
        .with_context(|| format!("读取 witness {:?} 失败", witness_path))?;
    let inputs = read_fp_array(&witness_json, "inputs")
        .or_else(|_| read_fp_array(&witness_json, "input_data"))
        .with_context(|| format!("witness {:?} 缺少 inputs/input_data", witness_path))?;
    let outputs = read_fp_array(&witness_json, "outputs")
        .or_else(|_| read_fp_array(&witness_json, "output"))
        .with_context(|| format!("witness {:?} 缺少 outputs/output", witness_path))?;
    if inputs.len() != outputs.len() {
        return Err(anyhow!(
            "witness 输入/输出长度不一致: in={}, out={}, path={:?}",
            inputs.len(),
            outputs.len(),
            witness_path
        ));
    }

    let circuit = InferenceCircuit { inputs, outputs };
    let shape = format!("len={}", circuit.inputs.len());
    let cache_key = leaf_cache_key(params_path, "inference_basic", &shape);
    let mut generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(params_k);
    generator
        .load_params(params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;

    verify_and_wrap_leaf(record, &mut generator, circuit, vec![], cache_key)
}

fn load_leaf_snark_training_enhanced(
    record: &ProofRecord,
    params_path: &Path,
    params_k: u32,
) -> Result<(Snark, String)> {
    let weights_old_path = record
        .source
        .weights_old
        .clone()
        .or_else(|| source_path_from_raw(record, "weights_old"))
        .ok_or_else(|| anyhow!("training_enhanced 缺少 weights_old 路径: {:?}", record.path))?;
    let weights_new_path = record
        .source
        .weights_new
        .clone()
        .or_else(|| source_path_from_raw(record, "weights_new"))
        .ok_or_else(|| anyhow!("training_enhanced 缺少 weights_new 路径: {:?}", record.path))?;
    let gradients_path = record
        .source
        .gradients
        .clone()
        .or_else(|| source_path_from_raw(record, "gradients"))
        .ok_or_else(|| anyhow!("training_enhanced 缺少 gradients 路径: {:?}", record.path))?;
    let training_witness_path = record
        .source
        .training_witness
        .clone()
        .or_else(|| source_path_from_raw(record, "training_witness"))
        .or_else(|| source_path_from_raw(record, "verifier_witness"))
        .or_else(|| source_path_from_raw(record, "witness"))
        .ok_or_else(|| {
            anyhow!(
                "training_enhanced 缺少 training_witness 路径: {:?}",
                record.path
            )
        })?;

    let weights_before = read_fp_array(&read_json_file(&weights_old_path)?, "weights")
        .with_context(|| format!("读取 weights_old {:?} 失败", weights_old_path))?;
    let weights_after = read_fp_array(&read_json_file(&weights_new_path)?, "weights")
        .with_context(|| format!("读取 weights_new {:?} 失败", weights_new_path))?;
    let gradient_record = load_gradient_record_from_file(&gradients_path)
        .with_context(|| format!("读取 gradients {:?} 失败", gradients_path))?;
    let derived_gradients = derive_gradients(
        &weights_before,
        &weights_after,
        gradient_record.learning_rate,
    )?;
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
    let training_witness = load_training_witness(&training_witness_path)?;
    validate_training_optimizer_dp_semantics(&gradient_record, &training_witness)?;
    verify_training_round_trace_binding(
        &training_witness,
        &weights_before,
        &gradient_record.gradients,
        &weights_after,
    )?;
    let optimizer_dp_witness =
        build_optimizer_dp_witness_from_trace(&gradient_record, &training_witness)?;
    let lookup_meta_path = record
        .source
        .lookup_meta
        .clone()
        .or_else(|| source_path_from_raw(record, "lookup_meta"));
    let lookup_meta = load_lookup_meta_hint(&training_witness_path, lookup_meta_path)?;
    let forward =
        ForwardWitness::from_training_witness_with_meta(&training_witness, lookup_meta.as_ref())
            .map_err(|e| anyhow!("构建 ForwardWitness 失败: {e}"))?
            .ok_or_else(|| anyhow!("training_witness 缺少前向数据，无法验证增强训练证明"))?;

    let mut env_guards = Vec::<ScopedEnvVar>::new();
    if let Some(fixed) = record.fixed_weights {
        let scope = if fixed { "training" } else { "none" };
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_SCOPE",
            scope.to_string(),
        ));
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_TRAINING",
            if fixed { "1" } else { "0" }.to_string(),
        ));
    }

    let fixed_weights_for_key = record
        .fixed_weights
        .unwrap_or_else(fixed_weights_enabled_training);
    let (computed_hex, computed_bytes) = if fixed_weights_for_key {
        digest_training_layer_params_hex_and_bytes(&training_witness)?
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
    let student_len = training_witness.softmax_outputs.student.len();
    let weights_len = weights_before.len();
    let learning_rate = gradient_record.learning_rate;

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

    let shape = format!(
        "weights_len={} layers={} student_len={}",
        weights_len, layer_count, student_len
    );
    let cache_key = leaf_cache_key(params_path, "training_enhanced", &shape);
    let mut generator: ProofGenerator<TrainingEnhancedCircuit> = ProofGenerator::new(params_k);
    generator
        .load_params(params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;

    verify_and_wrap_leaf(record, &mut generator, circuit, public_inputs, cache_key)
}

fn resolve_relative_path(base: &Path, child: &str) -> PathBuf {
    let raw = child.trim();
    let candidate = PathBuf::from(raw);
    if candidate.is_absolute() {
        return candidate;
    }

    let base_dir = base.parent().unwrap_or_else(|| Path::new(""));
    let base_joined = base_dir.join(&candidate);
    if base_joined.exists() {
        return base_joined;
    }
    if candidate.exists() {
        return candidate;
    }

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

    base_joined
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

        *min_val = (*min_val)
            .min(lower_raw.saturating_sub(max_in))
            .min(min_in.saturating_sub(upper_raw));
        *max_val = (*max_val)
            .max(lower_raw.saturating_sub(min_in))
            .max(max_in.saturating_sub(upper_raw));
    }
}

fn quantize_fp_to_raw_i64(value: Fp, scale: i64) -> i64 {
    if scale <= 0 {
        return 0;
    }
    let scaled = fp_to_float(value) * (scale as f64);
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

fn build_relu_table_for_inference(witness: &InferenceWitness) -> Result<Option<ReluTable>> {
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
        let mut uniq = BTreeSet::<i64>::new();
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
                "Softmax unique inputs too large: {} > {}",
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

fn set_env_bool_guard(guards: &mut Vec<ScopedEnvVar>, key: &'static str, value: bool) {
    guards.push(ScopedEnvVar::set(
        key,
        if value { "1" } else { "0" }.to_string(),
    ));
}

fn apply_scales_from_inference_witness(
    witness_path: &Path,
    guards: &mut Vec<ScopedEnvVar>,
) -> Result<()> {
    let raw = read_json_file(witness_path)
        .with_context(|| format!("读取 inference witness {:?} 失败", witness_path))?;
    let quant_scale = raw
        .get("quant_scale")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0);
    let weight_scale = raw
        .get("weight_scale")
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0);

    if let Some(q) = quant_scale {
        guards.push(ScopedEnvVar::set("PROXYZK_QUANT_SCALE", q.to_string()));
    }
    if let Some(w) = weight_scale {
        guards.push(ScopedEnvVar::set("PROXYZK_WEIGHT_SCALE", w.to_string()));
    }
    Ok(())
}

fn apply_inference_stage_autoprune_env(
    stage_witness: &crate::utils::inference_witness::StageWitness,
    guards: &mut Vec<ScopedEnvVar>,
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

    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_SOFTMAX", has_softmax);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_ACTIVATIONS", has_activations);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_NORM", has_norm);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_CLIP", has_clip);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_ELEMENTWISE", has_elementwise);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_MAXPOOL", has_maxpool);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_AVGPOOL", has_avgpool);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_FLATTEN", has_flatten);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_PADDING", has_padding);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_CONCAT", has_concat);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_SPLIT", has_split);
    set_env_bool_guard(guards, "PROXYZK_WITNESS_HAS_CONSTANT", has_constant);
    set_env_bool_guard(
        guards,
        "PROXYZK_WITNESS_MAXPOOL_KERNEL_GT1",
        maxpool_kernel_gt1,
    );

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

fn infer_stage_public_inputs_path(proof_path: &Path, raw: &Value) -> Option<PathBuf> {
    let stage = raw.get("stage")?;
    let stage_index = stage.get("stage_index")?.as_u64()? as usize;
    let parent = proof_path.parent()?;

    let base_from_filename = proof_path
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|stem| {
            let pos = stem.rfind("_stage")?;
            let (base, suffix) = stem.split_at(pos);
            if base.is_empty() || suffix.len() != 8 {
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

fn build_stage_chunk_from_record(
    record: &ProofRecord,
    witness: &InferenceWitness,
) -> Result<StageChunk> {
    let stage = record
        .raw
        .get("stage")
        .ok_or_else(|| anyhow!("inference_stage 缺少 stage 元数据: {:?}", record.path))?;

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

    let name_range = record
        .raw
        .get("key_cache")
        .and_then(|v| v.get("shape"))
        .and_then(|v| v.as_str())
        .and_then(|shape| {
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
        (s, e)
    } else if let Some((s, e)) = default_range {
        (s, e)
    } else {
        return Err(anyhow!(
            "inference_stage 缺少 layer_range 且无法从 key_cache.shape 推断范围: {:?}",
            record.path
        ));
    };

    let stage_index = stage
        .get("stage_index")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;

    let tile_binding: Option<StageTileBinding> = stage
        .get("tile")
        .filter(|v| !v.is_null())
        .and_then(|v| serde_json::from_value::<StageSpecTileFile>(v.clone()).ok())
        .and_then(|tile| tile_binding_from_chunk(None, Some(tile)));

    let tile_plan: Option<LayerTilePlan> = stage
        .get("tile_plan")
        .filter(|v| !v.is_null())
        .and_then(|v| serde_json::from_value(v.clone()).ok());

    Ok(StageChunk {
        stage_index,
        layer_start,
        layer_end,
        patch_index: stage
            .get("patch_index")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize),
        patch_row: stage
            .get("patch_row")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize),
        patch_col: stage
            .get("patch_col")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize),
        patch_region: stage
            .get("patch_region")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        witness_name: stage
            .get("stage_name")
            .or_else(|| stage.get("witness_name"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
        tile: tile_binding,
        tile_plan,
    })
}

fn load_leaf_snark_inference_enhanced(
    record: &ProofRecord,
    params_path: &Path,
    params_k: u32,
    stage_mode: bool,
) -> Result<(Snark, String)> {
    let witness_path = record
        .source
        .witness
        .clone()
        .or_else(|| source_path_from_raw(record, "verifier_witness"))
        .or_else(|| source_path_from_raw(record, "witness"))
        .ok_or_else(|| anyhow!("inference_enhanced 缺少 witness 路径: {:?}", record.path))?;
    let model_path = record
        .source
        .model
        .clone()
        .or_else(|| source_path_from_raw(record, "model"))
        .ok_or_else(|| anyhow!("inference_enhanced 缺少 model 路径: {:?}", record.path))?;
    let quant_meta = record
        .source
        .quant_meta
        .clone()
        .or_else(|| source_path_from_raw(record, "quant_meta"));
    let lookup_meta = record
        .source
        .lookup_meta
        .clone()
        .or_else(|| source_path_from_raw(record, "lookup_meta"));

    let mut env_guards = Vec::<ScopedEnvVar>::new();
    env_guards.push(ScopedEnvVar::set(
        "PROXYZK_WITNESS_ALLOW_EMPTY_VALUES",
        "1".to_string(),
    ));
    if let Some(fixed) = record.fixed_weights {
        let scope = if fixed { "inference" } else { "none" };
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_SCOPE",
            scope.to_string(),
        ));
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS",
            if fixed { "1" } else { "0" }.to_string(),
        ));
    }
    apply_scales_from_inference_witness(&witness_path, &mut env_guards)?;

    let (witness, _) = InferenceWitness::from_paths(
        model_path.as_path(),
        witness_path.as_path(),
        quant_meta,
        lookup_meta,
    )?;
    let relu_table = build_relu_table_for_inference(&witness)?;
    let softmax_table = build_softmax_table_for_inference(&witness)?;

    let chunk = if stage_mode {
        build_stage_chunk_from_record(record, &witness)?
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
    let ops_fingerprint = apply_inference_stage_autoprune_env(&stage_witness, &mut env_guards);
    let stage_input_len = stage_witness.model_input.len();
    let stage_output_len = stage_witness.model_output.len();

    let stage_output_hash = poseidon_hash_outputs(&stage_witness.model_output);
    let stage_input_hash = poseidon_hash_outputs(&stage_witness.model_input);

    let public_inputs = if stage_mode {
        if let Some(path) = infer_stage_public_inputs_path(&record.path, &record.raw) {
            if path.exists() {
                read_public_inputs_columns(&path)?
            } else {
                if record.public_inputs.len() >= 2
                    && (record.public_inputs[0] != stage_output_hash
                        || record.public_inputs[1] != stage_input_hash)
                {
                    return Err(anyhow!(
                        "stage public_inputs 文件缺失且 hash 不匹配: proof={:?}",
                        record.path
                    ));
                }
                vec![
                    stage_witness.model_output.clone(),
                    vec![stage_output_hash],
                    vec![stage_output_hash],
                    vec![stage_input_hash],
                ]
            }
        } else {
            vec![
                stage_witness.model_output.clone(),
                vec![stage_output_hash],
                vec![stage_output_hash],
                vec![stage_input_hash],
            ]
        }
    } else {
        vec![
            stage_witness.model_output.clone(),
            vec![stage_output_hash],
            vec![stage_output_hash],
            vec![stage_input_hash],
        ]
    };

    let circuit = InferenceEnhancedCircuit::new(stage_witness, relu_table, softmax_table);
    let shape = format!(
        "stage={} range={}..{} in_len={} out_len={} ops={}",
        chunk.stage_index,
        chunk.layer_start,
        chunk.layer_end,
        stage_input_len,
        stage_output_len,
        ops_fingerprint,
    );
    let variant = if stage_mode {
        "inference_enhanced_stage"
    } else {
        "inference_enhanced"
    };
    let cache_key = leaf_cache_key(params_path, variant, &shape);

    let mut generator: ProofGenerator<InferenceEnhancedCircuit> = ProofGenerator::new(params_k);
    generator
        .load_params(params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;

    verify_and_wrap_leaf(record, &mut generator, circuit, public_inputs, cache_key)
}

fn load_leaf_snark_mutual_basic(
    record: &ProofRecord,
    params_path: &Path,
    params_k: u32,
) -> Result<(Snark, String)> {
    let witness_path = record
        .source
        .witness
        .clone()
        .or_else(|| source_path_from_raw(record, "witness"))
        .ok_or_else(|| anyhow!("mutual_basic 缺少 witness 路径: {:?}", record.path))?;

    let witness_json = read_json_file(&witness_path)
        .with_context(|| format!("读取 mutual witness {:?} 失败", witness_path))?;
    let model_a = read_fp_array(&witness_json, "model_a").context("witness 缺少 model_a")?;
    let model_b = read_fp_array(&witness_json, "model_b").context("witness 缺少 model_b")?;
    if model_a.len() != model_b.len() {
        return Err(anyhow!(
            "互学习 witness 长度不一致: model_a={}, model_b={}",
            model_a.len(),
            model_b.len()
        ));
    }

    let mut env_guards = Vec::<ScopedEnvVar>::new();
    env_guards.push(ScopedEnvVar::set(
        "PROXYZK_MUTUAL_ENABLE_KL",
        "0".to_string(),
    ));
    if let Some(fixed) = record.fixed_weights {
        let scope = if fixed { "mutual" } else { "none" };
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_SCOPE",
            scope.to_string(),
        ));
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_MUTUAL",
            if fixed { "1" } else { "0" }.to_string(),
        ));
    }

    let fixed_weights_for_key = record
        .fixed_weights
        .unwrap_or_else(fixed_weights_enabled_mutual);
    let weights_digest_for_key = if fixed_weights_for_key {
        record
            .weights_digest_hex
            .as_deref()
            .map(|s| s.to_string())
            .or_else(|| Some(digest_fp_values_hex(model_a.iter().chain(model_b.iter()))))
    } else {
        None
    };

    let model_len = model_a.len();
    let circuit = MutualLearningCircuit::new_basic(model_a, model_b);
    let public_inputs = circuit.public_inputs();

    let shape = format!(
        "len={} kl=0 fixed={} digest={}",
        model_len,
        fixed_weights_for_key as u8,
        weights_digest_for_key.as_deref().unwrap_or("none")
    );
    let cache_key = leaf_cache_key(params_path, "mutual_basic", &shape);
    let mut generator: ProofGenerator<MutualLearningCircuit> = ProofGenerator::new(params_k);
    generator
        .load_params(params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;

    verify_and_wrap_leaf(record, &mut generator, circuit, public_inputs, cache_key)
}

fn load_leaf_snark_mutual_enhanced(
    record: &ProofRecord,
    params_path: &Path,
    params_k: u32,
) -> Result<(Snark, String)> {
    let training_path = record
        .source
        .training_witness
        .clone()
        .or_else(|| source_path_from_raw(record, "training_witness"))
        .or_else(|| source_path_from_raw(record, "verifier_witness"))
        .or_else(|| source_path_from_raw(record, "witness"))
        .ok_or_else(|| {
            anyhow!(
                "mutual_enhanced 缺少 training_witness 路径: {:?}",
                record.path
            )
        })?;
    let training_witness = load_training_witness(&training_path)?;

    let lookup_meta_path = record
        .source
        .lookup_meta
        .clone()
        .or_else(|| source_path_from_raw(record, "lookup_meta"));
    let lookup_meta = load_lookup_meta_hint(&training_path, lookup_meta_path)?;

    let mut env_guards = Vec::<ScopedEnvVar>::new();
    env_guards.push(ScopedEnvVar::set(
        "PROXYZK_MUTUAL_ENABLE_KL",
        "1".to_string(),
    ));
    env_guards.push(ScopedEnvVar::set(
        "PROXYZK_MUTUAL_ENABLE_CE",
        "1".to_string(),
    ));
    env_guards.push(ScopedEnvVar::set(
        "PROXYZK_MUTUAL_ENABLE_MSE",
        "1".to_string(),
    ));
    if let Some(fixed) = record.fixed_weights {
        let scope = if fixed { "mutual" } else { "none" };
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_SCOPE",
            scope.to_string(),
        ));
        env_guards.push(ScopedEnvVar::set(
            "PROXYZK_FIXED_WEIGHTS_MUTUAL",
            if fixed { "1" } else { "0" }.to_string(),
        ));
    }

    let fixed_weights_for_key = record
        .fixed_weights
        .unwrap_or_else(fixed_weights_enabled_mutual);
    let (computed_hex, computed_bytes) = if fixed_weights_for_key {
        digest_training_layer_params_hex_and_bytes(&training_witness)?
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

    let teacher_len = training_witness.softmax_outputs.teacher.len();
    let student_len = training_witness.softmax_outputs.student.len();

    let circuit = MutualLearningCircuit::new_enhanced(&training_witness, lookup_meta.as_ref())
        .map_err(|e| anyhow!("构建互学习增强电路失败: {e}"))?
        .with_bound_weights_digest(bound_digest_bytes);
    let public_inputs = circuit.public_inputs();

    let shape = format!(
        "teacher_len={} student_len={} kl=1 fixed={} digest={}",
        teacher_len,
        student_len,
        fixed_weights_for_key as u8,
        weights_digest_for_key.as_deref().unwrap_or("none")
    );
    let cache_key = leaf_cache_key(params_path, "mutual_enhanced", &shape);

    let mut generator: ProofGenerator<MutualLearningCircuit> = ProofGenerator::new(params_k);
    generator
        .load_params(params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;

    verify_and_wrap_leaf(record, &mut generator, circuit, public_inputs, cache_key)
}

fn load_optional_json(path: Option<PathBuf>) -> Result<Option<Value>> {
    if let Some(p) = path {
        if !p.exists() {
            return Ok(None);
        }
        read_json_file(&p).map(Some)
    } else {
        Ok(None)
    }
}

fn verify_sigma_lookup_file(path: &Path) -> Result<()> {
    let value =
        read_json_file(path).with_context(|| format!("读取/解析 sigma_lookup {:?} 失败", path))?;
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

fn load_leaf_snark_dp(
    record: &ProofRecord,
    params_path: &Path,
    params_k: u32,
) -> Result<(Snark, String)> {
    let witness_path = record
        .source
        .witness
        .clone()
        .or_else(|| source_path_from_raw(record, "witness"))
        .ok_or_else(|| anyhow!("dp 缺少 witness 路径: {:?}", record.path))?;

    let dp_json = read_json_file(&witness_path)
        .with_context(|| format!("读取 dp witness {:?} 失败", witness_path))?;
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
        .map(|p| {
            let parent = witness_path.parent().unwrap_or_else(|| Path::new(""));
            let path = PathBuf::from(p);
            if path.is_absolute() {
                path
            } else {
                parent.join(path)
            }
        })
        .or_else(|| record.source.sigma_lookup.clone())
        .or_else(|| source_path_from_raw(record, "sigma_lookup"))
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

    let privacy_params_json = load_optional_json(
        record
            .source
            .privacy_params
            .clone()
            .or_else(|| source_path_from_raw(record, "privacy_params")),
    )?;
    let privacy_trace_json = load_optional_json(
        record
            .source
            .privacy_trace
            .clone()
            .or_else(|| source_path_from_raw(record, "privacy_trace")),
    )?;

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

    if noise_bound_float == 0.0 {
        if let Some(ref params) = privacy_params_json {
            if let Some(bounds) = params.get("noise_bounds") {
                if let Some(val) = bounds.get("upper") {
                    noise_bound_float = json_value_to_f64(val)?;
                }
            }
            if noise_bound_float == 0.0 {
                if let Some(sigma_val) = params.get("noise_params").and_then(|v| v.get("sigma")) {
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
        original_fp,
        noise_fp,
        epsilon_int,
        epsilon_bound_int,
        delta_int,
        delta_bound_int,
        noise_bound_fp,
        noise_slack_fp,
        noise_seed,
    );
    let public_inputs = circuit.public_inputs();

    let shape = format!("len={}", noise_len);
    let cache_key = leaf_cache_key(params_path, "dp", &shape);
    let mut generator: ProofGenerator<DPCircuit> = ProofGenerator::new(params_k);
    generator
        .load_params(params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;

    verify_and_wrap_leaf(record, &mut generator, circuit, public_inputs, cache_key)
}

fn load_leaf_snark_for_record(
    default_params_path: &Path,
    default_params_k: u32,
    record: &ProofRecord,
) -> Result<(Snark, String, String)> {
    ensure_poseidon_transcript(record)?;

    let kind = RecursiveLeafKind::detect(record).ok_or_else(|| {
        anyhow!(
            "完整递归模式暂不支持该 leaf 类型：proof={:?}, proof_type={}, circuit_variant={:?}",
            record.path,
            record.proof_type,
            record.circuit_variant
        )
    })?;

    let params_path = resolve_leaf_params_path(record, default_params_path);
    if !params_path.exists() {
        return Err(anyhow!(
            "leaf 参数文件不存在: {:?} (proof={:?})",
            params_path,
            record.path
        ));
    }

    let params_k = record.params_k.unwrap_or(default_params_k);
    let (snark, vk_hash) = match kind {
        RecursiveLeafKind::InferenceBasic => {
            load_leaf_snark_inference_basic(record, &params_path, params_k)
        }
        RecursiveLeafKind::TrainingEnhanced => {
            load_leaf_snark_training_enhanced(record, &params_path, params_k)
        }
        RecursiveLeafKind::InferenceEnhancedStage => {
            load_leaf_snark_inference_enhanced(record, &params_path, params_k, true)
        }
        RecursiveLeafKind::InferenceEnhanced => {
            load_leaf_snark_inference_enhanced(record, &params_path, params_k, false)
        }
        RecursiveLeafKind::MutualBasic => {
            load_leaf_snark_mutual_basic(record, &params_path, params_k)
        }
        RecursiveLeafKind::MutualEnhanced => {
            load_leaf_snark_mutual_enhanced(record, &params_path, params_k)
        }
        RecursiveLeafKind::Dp => load_leaf_snark_dp(record, &params_path, params_k),
    }?;

    Ok((snark, record.path.to_string_lossy().into_owned(), vk_hash))
}

fn prove_recursive_node(params: &ParamsKZG<Bn256>, children: Vec<Snark>) -> Result<(Snark, usize)> {
    let circuit = RecursiveVerifierCircuit::<SHPLONK>::new(params, children);
    let expected_instance_len = circuit.instances.len();
    let pk = gen_pk(params, &circuit, None::<&Path>);
    let snark = gen_snark_shplonk(params, &pk, circuit, None::<&Path>);
    let produced_len = snark.instances.iter().map(Vec::len).sum::<usize>();
    if produced_len != expected_instance_len {
        return Err(anyhow!(
            "递归节点 public input 长度不一致: expected={}, got={}",
            expected_instance_len,
            produced_len
        ));
    }
    Ok((snark, produced_len))
}

fn build_recursive_tree_from_base_snarks(
    params: &ParamsKZG<Bn256>,
    base_snarks: Vec<Snark>,
    leaf_count: usize,
) -> Result<(Vec<RecursiveLevelInfo>, Node, Option<Vec<Snark>>)> {
    let mut levels = Vec::<RecursiveLevelInfo>::new();

    // L0: leaf verifier circuits (1 child each)
    let mut current_nodes = Vec::<Node>::with_capacity(base_snarks.len());
    for snark in base_snarks {
        let (wrapped, _) = prove_recursive_node(params, vec![snark])?;
        current_nodes.push(Node {
            snark: wrapped,
            covered_leaf_count: 1,
        });
    }
    levels.push(RecursiveLevelInfo {
        level: 0,
        node_kind: "leaf_verifier".into(),
        input_nodes: leaf_count,
        output_nodes: current_nodes.len(),
    });

    let mut root_children: Option<Vec<Snark>> = None;

    // L>=1: parent verifier circuits (2 children each, odd carry)
    let mut level_index = 1usize;
    while current_nodes.len() > 1 {
        let input_count = current_nodes.len();
        let mut next_nodes = Vec::<Node>::new();
        let mut iter_nodes = current_nodes.into_iter();
        loop {
            let Some(left) = iter_nodes.next() else {
                break;
            };
            if let Some(right) = iter_nodes.next() {
                let children = vec![left.snark.clone(), right.snark.clone()];
                let (parent_snark, _) = prove_recursive_node(params, children.clone())?;
                if input_count == 2 {
                    root_children = Some(children);
                }
                next_nodes.push(Node {
                    snark: parent_snark,
                    covered_leaf_count: left.covered_leaf_count + right.covered_leaf_count,
                });
            } else {
                next_nodes.push(left);
            }
        }

        levels.push(RecursiveLevelInfo {
            level: level_index,
            node_kind: "parent_verifier".into(),
            input_nodes: input_count,
            output_nodes: next_nodes.len(),
        });
        current_nodes = next_nodes;
        level_index += 1;
    }

    let root = current_nodes
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("递归树为空"))?;
    Ok((levels, root, root_children))
}

/// 完整递归 SNARK 聚合（支持：inference_basic / training_enhanced /
/// inference_enhanced_stage / mutual / dp，且 leaf transcript 必须为 Poseidon）。
///
/// 结构：
/// 1) leaf verifier circuit：每个叶子都先包一层“单证明验证电路”；
/// 2) parent verifier circuit：按二叉树逐层验证上一层 proof；
/// 3) 父层 public inputs 显式暴露：accumulator limbs + flatten(child public inputs)。
pub fn aggregate_recursive_snark_inference_basic(
    params_path: PathBuf,
    proof_paths: Vec<PathBuf>,
    output_path: PathBuf,
    k: u32,
) -> Result<()> {
    if proof_paths.len() < 2 {
        return Err(anyhow!(
            "完整递归聚合至少需要两个证明，当前仅提供 {} 个",
            proof_paths.len()
        ));
    }
    if !params_path.exists() {
        return Err(anyhow!("参数文件不存在: {:?}", params_path));
    }

    let mut outer_generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(k);
    outer_generator
        .load_params(&params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;
    let params_k = outer_generator.params_k();
    let _transcript_guard = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "poseidon".to_string());

    let mut leaf_paths = Vec::with_capacity(proof_paths.len());
    let mut leaf_vk_hash_hex = Vec::with_capacity(proof_paths.len());
    let mut base_snarks = Vec::<Snark>::with_capacity(proof_paths.len());

    for proof_path in &proof_paths {
        let record = ProofRecord::from_file(proof_path)
            .with_context(|| format!("读取 leaf 证明失败: {proof_path:?}"))?;
        let (snark, path, vk_hash) = load_leaf_snark_for_record(&params_path, params_k, &record)
            .with_context(|| {
                format!(
                    "构建完整递归 leaf 失败: proof={:?}, proof_type={}, circuit_variant={:?}",
                    record.path, record.proof_type, record.circuit_variant
                )
            })?;
        base_snarks.push(snark);
        leaf_paths.push(path);
        leaf_vk_hash_hex.push(vk_hash);
    }

    let params = outer_generator.params()?;
    let (levels, root, _) =
        build_recursive_tree_from_base_snarks(params, base_snarks, proof_paths.len())?;
    let root_public_inputs_hex: Vec<String> = root
        .snark
        .instances
        .iter()
        .flat_map(|column| column.iter())
        .map(fp_to_hex)
        .collect();
    let root_proof_hex = hex::encode(root.snark.proof());
    let root_proof_sha256_hex = {
        let mut hasher = Sha256::new();
        hasher.update(root.snark.proof());
        hex::encode(hasher.finalize())
    };
    let root_snark_b64 = Some(
        base64::engine::general_purpose::STANDARD
            .encode(bincode::serialize(&root.snark).context("序列化 root snark 失败")?),
    );

    let artifact = RecursiveSnarkAggregationArtifact {
        status: "generated",
        proof_type: "aggregation_recursive_snark",
        transcript: "poseidon",
        aggregation_mode: "in_circuit_recursive",
        params: params_path.to_string_lossy().into_owned(),
        params_k,
        leaves: leaf_paths.len(),
        leaf_paths,
        leaf_vk_hash_hex,
        public_input_binding:
            "parent_public_inputs = [accumulator_limbs || flatten(child_public_inputs)]".into(),
        levels,
        root_covering_leaves: root.covered_leaf_count,
        root_proof_hex,
        root_public_inputs_hex,
        root_proof_sha256_hex,
        root_snark_b64,
    };

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("创建输出目录 {:?} 失败", parent))?;
        }
    }
    let serialized = serde_json::to_string_pretty(&artifact)?;
    fs::write(&output_path, serialized)
        .with_context(|| format!("写入递归聚合产物 {:?} 失败", output_path))?;

    Ok(())
}

/// 通用 full-recursive 聚合入口（真正 snark-in-snark）。
///
/// 说明：历史函数名 `aggregate_recursive_snark_inference_basic` 已支持
/// inference/training/mutual/dp 等多种 leaf（由 `load_leaf_snark_for_record` 分派），
/// 这里提供一个语义更准确的对外包装。
pub fn aggregate_recursive_snark(
    params_path: PathBuf,
    proof_paths: Vec<PathBuf>,
    output_path: PathBuf,
    k: u32,
) -> Result<()> {
    aggregate_recursive_snark_inference_basic(params_path, proof_paths, output_path, k)
}

#[derive(Deserialize)]
struct RecursiveSnarkArtifactVerifyInput {
    root_snark_b64: Option<String>,
}

/// 通过“重放 leaf->tree 构建”拿到 root VK，然后验证产物中的 root snark。
/// 该函数可用于 correctness test / benchmark 的 verifier-time 统计。
pub fn verify_recursive_snark_artifact_by_replay(
    params_path: PathBuf,
    proof_paths: Vec<PathBuf>,
    artifact_path: PathBuf,
    k: u32,
) -> Result<()> {
    verify_recursive_snark_artifact_by_replay_with_metrics(
        params_path,
        proof_paths,
        artifact_path,
        k,
    )
    .map(|_| ())
}

pub fn verify_recursive_snark_artifact_by_replay_with_metrics(
    params_path: PathBuf,
    proof_paths: Vec<PathBuf>,
    artifact_path: PathBuf,
    k: u32,
) -> Result<RecursiveReplayVerifyMetrics> {
    let total_start = Instant::now();
    if proof_paths.len() < 2 {
        return Err(anyhow!(
            "递归验证至少需要两个叶子证明，当前仅提供 {} 个",
            proof_paths.len()
        ));
    }
    let artifact_text = fs::read_to_string(&artifact_path)
        .with_context(|| format!("读取递归聚合产物 {:?} 失败", artifact_path))?;
    let artifact: RecursiveSnarkArtifactVerifyInput = serde_json::from_str(&artifact_text)
        .with_context(|| format!("解析递归聚合产物 {:?} 失败", artifact_path))?;
    let root_snark_b64 = artifact
        .root_snark_b64
        .ok_or_else(|| anyhow!("聚合产物缺少 root_snark_b64: {:?}", artifact_path))?;
    let root_snark_bytes = base64::engine::general_purpose::STANDARD
        .decode(root_snark_b64.as_bytes())
        .context("解析 root_snark_b64 失败")?;
    let root_snark: Snark =
        bincode::deserialize(&root_snark_bytes).context("反序列化 root snark 失败")?;

    let mut outer_generator: ProofGenerator<InferenceCircuit> = ProofGenerator::new(k);
    outer_generator
        .load_params(&params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;
    let params_k = outer_generator.params_k();
    let _transcript_guard = ScopedEnvVar::set("PROXYZK_PROOF_TRANSCRIPT", "poseidon".to_string());

    let leaf_start = Instant::now();
    let mut base_snarks = Vec::<Snark>::with_capacity(proof_paths.len());
    for proof_path in &proof_paths {
        let record = ProofRecord::from_file(proof_path)
            .with_context(|| format!("读取 leaf 证明失败: {proof_path:?}"))?;
        let (snark, _, _) = load_leaf_snark_for_record(&params_path, params_k, &record)?;
        base_snarks.push(snark);
    }
    let leaf_replay_time_ms = leaf_start.elapsed().as_millis();

    let params = outer_generator.params()?;
    let tree_start = Instant::now();
    let (_, _, root_children) =
        build_recursive_tree_from_base_snarks(params, base_snarks, proof_paths.len())?;
    let tree_replay_time_ms = tree_start.elapsed().as_millis();
    let root_children = root_children.ok_or_else(|| anyhow!("无法重放得到 root children"))?;
    let root_circuit = RecursiveVerifierCircuit::<SHPLONK>::new(params, root_children);
    let mut verify_generator: ProofGenerator<RecursiveVerifierCircuit<SHPLONK>> =
        ProofGenerator::new(params_k);
    verify_generator
        .load_params(&params_path)
        .with_context(|| format!("加载参数文件 {:?} 失败", params_path))?;
    let cache_key = leaf_cache_key(
        params_path.as_path(),
        "recursive_root_verify",
        &format!("leaves={}", proof_paths.len()),
    );
    let (keypair, _) = verify_generator.prepare_keypair_cached(&root_circuit, cache_key)?;
    let root_verify_start = Instant::now();
    verify_generator
        .verify_with_vk(keypair.as_ref(), root_snark.proof(), &root_snark.instances)
        .context("root snark 验证失败")?;
    let root_verify_time_ms = root_verify_start.elapsed().as_millis();

    Ok(RecursiveReplayVerifyMetrics {
        leaves: proof_paths.len(),
        leaf_replay_time_ms,
        tree_replay_time_ms,
        root_verify_time_ms,
        total_time_ms: total_start.elapsed().as_millis(),
    })
}
