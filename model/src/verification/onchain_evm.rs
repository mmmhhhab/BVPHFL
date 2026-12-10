use anyhow::{anyhow, Context, Result};
use halo2curves::bn256::Fr as Fp;
use halo2curves::ff::PrimeField;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::borrow::Cow;
use std::fs;
use std::path::{Path, PathBuf};

use crate::circuits::aggregation::recursive_zk::validate_training_optimizer_dp_semantics;
use crate::circuits::aggregation::recursive_zk::{
    aggregation_root_from_leaves, AggregationRootCircuit, AggregationRootOnchainCircuit,
};
use crate::circuits::proofs::prover::ProofGenerator;
use crate::circuits::proofs::training_enhanced::{
    build_optimizer_dp_witness_from_trace, ForwardWitness, TrainingEnhancedCircuit,
};
use crate::utils::inference_witness::StageChunk;
use crate::utils::json_utils::{
    load_gradient_record_from_file, load_gradients_and_lr_from_file, GradientFileRecord,
};
use crate::utils::quantization::QuantConfig;
use crate::utils::witness::{LookupTableMeta, TrainingWitness};

#[cfg(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier"))]
use snark_verifier_sdk::evm::{
    encode_calldata, evm_verify_result, gen_evm_proof_gwc, gen_evm_proof_shplonk,
    gen_evm_verifier_gwc, gen_evm_verifier_shplonk, native_verify_evm_proof_gwc,
    native_verify_evm_proof_shplonk,
};

#[cfg(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier"))]
impl snark_verifier_sdk::CircuitExt<Fp> for AggregationRootOnchainCircuit {
    fn instances(&self) -> Vec<Vec<Fp>> {
        if self.leaves.is_empty() {
            return vec![vec![]];
        }
        let root =
            crate::circuits::aggregation::recursive_zk::aggregation_root_from_leaves(&self.leaves);
        let mut col = self.leaves.clone();
        col.push(root);
        vec![col]
    }
}

#[cfg(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier"))]
impl snark_verifier_sdk::CircuitExt<Fp> for AggregationRootCircuit {
    fn instances(&self) -> Vec<Vec<Fp>> {
        if self.leaves.is_empty() {
            return vec![vec![]];
        }
        let root = aggregation_root_from_leaves(&self.leaves);
        vec![vec![root]]
    }
}

#[cfg(any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier"))]
impl snark_verifier_sdk::CircuitExt<Fp> for TrainingEnhancedCircuit {
    fn instances(&self) -> Vec<Vec<Fp>> {
        self.evm_instances
            .clone()
            .unwrap_or_else(|| vec![vec![], vec![]])
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OnchainEvmBundle {
    pub status: String,
    pub circuit: String,
    pub pcs: String,
    pub params: String,
    pub params_k: u32,
    pub leaves: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub proof_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_proof: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instance_columns: Option<Vec<usize>>,
    pub instances_hex: Vec<String>,
    pub proof_hex: String,
    pub calldata_hex: String,
    pub verifier_sol: String,
    pub contract_name: String,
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
    Option::<Fp>::from(Fp::from_repr(repr)).ok_or_else(|| anyhow!("字段元素不在有效域内: {value}"))
}

fn fp_to_hex(value: &Fp) -> String {
    hex::encode(value.to_repr().as_ref())
}

fn json_str_path(value: Option<&Value>) -> Option<PathBuf> {
    value.and_then(|v| v.as_str()).map(PathBuf::from)
}

fn json_source_path(raw: &Value, key: &str) -> Option<PathBuf> {
    json_str_path(raw.get("source").and_then(|s| s.get(key)))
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

fn resolve_artifact_path(base: &Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        return path;
    }
    let base_parent = base.parent().unwrap_or_else(|| Path::new("."));
    let candidate = base_parent.join(&path);
    if candidate.exists() {
        return candidate;
    }
    let cwd_candidate = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(&path);
    if cwd_candidate.exists() {
        return cwd_candidate;
    }
    candidate
}

fn load_training_witness(path: &Path) -> Result<TrainingWitness> {
    let content =
        fs::read_to_string(path).with_context(|| format!("读取训练 witness {:?} 失败", path))?;
    serde_json::from_str(&content).with_context(|| format!("解析训练 witness {:?} 失败", path))
}

fn normalize_quant_meta_stem(stem: &str) -> Cow<'_, str> {
    for suffix in ["_training_witness", "_training", "_witness"] {
        if let Some(prefix) = stem.strip_suffix(suffix) {
            return Cow::Owned(prefix.to_string());
        }
    }
    Cow::Borrowed(stem)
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

fn apply_quant_meta(witness_path: &Path, explicit: Option<&PathBuf>) -> Result<Option<PathBuf>> {
    let candidate = explicit.cloned().or_else(|| infer_quant_meta_path_existing(witness_path));
    if let Some(path) = candidate {
        if path.exists() {
            let cfg = QuantConfig::read(&path)?;
            cfg.apply_env();
            return Ok(Some(path));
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

fn infer_gradients_path_from_training_witness(training_witness_path: &Path) -> Option<PathBuf> {
    let file_name = training_witness_path.file_name()?.to_string_lossy();
    let replaced = file_name.replace("training_witness", "gradients");
    if replaced == file_name {
        return None;
    }
    Some(training_witness_path.with_file_name(std::ffi::OsString::from(replaced)))
}

fn build_training_circuit_from_artifact(
    proof_path: &Path,
) -> Result<(TrainingEnhancedCircuit, Vec<Vec<Fp>>, PathBuf, String)> {
    let raw = fs::read_to_string(proof_path)
        .with_context(|| format!("读取 proof {:?} 失败", proof_path))?;
    let raw: Value = serde_json::from_str(&raw)
        .with_context(|| format!("解析 proof {:?} 失败", proof_path))?;
    let proof_type = raw
        .get("proof_type")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    if proof_type != "training" && proof_type != "training_stage" {
        return Err(anyhow!(
            "当前仅支持 training / training_stage 导出链上 bundle，实际为 {proof_type}"
        ));
    }

    let pis = parse_public_inputs_hex(&raw)?;
    if pis.len() != 2 {
        return Err(anyhow!(
            "{proof_type} public_inputs_hex 长度应为 2（loss/hash），实际为 {}",
            pis.len()
        ));
    }

    let training_path = json_source_path(&raw, "training_witness")
        .or_else(|| json_source_path(&raw, "verifier_witness"))
        .or_else(|| json_source_path(&raw, "witness"))
        .map(|p| resolve_artifact_path(proof_path, p))
        .ok_or_else(|| anyhow!("{proof_type} 缺少 training_witness/source 路径"))?;
    if !training_path.exists() {
        return Err(anyhow!("training_witness 不存在: {:?}", training_path));
    }

    let gradients_path = json_source_path(&raw, "gradients")
        .map(|p| resolve_artifact_path(proof_path, p))
        .or_else(|| infer_gradients_path_from_training_witness(training_path.as_path()));
    let gradient_record: Option<GradientFileRecord> = gradients_path
        .as_ref()
        .filter(|p| p.exists())
        .map(|path| load_gradient_record_from_file(path.as_path()))
        .transpose()?;
    let learning_rate = if let Some(hex_str) = raw.get("learning_rate_hex").and_then(|v| v.as_str())
    {
        fp_from_hex(hex_str)?
    } else if let Some(path) = gradients_path.as_ref().filter(|p| p.exists()) {
        let (_grads, lr) = load_gradients_and_lr_from_file(path.as_path())
            .with_context(|| format!("读取 learning_rate 失败: {:?}", path))?;
        lr
    } else {
        return Err(anyhow!(
            "{proof_type} 缺少 learning_rate_hex 且无法从 gradients 复原"
        ));
    };

    let quant_meta_path = json_source_path(&raw, "quant_meta")
        .or_else(|| json_source_path(&raw, "quantization_meta"))
        .map(|p| resolve_artifact_path(proof_path, p));
    let _quant_meta_used = apply_quant_meta(training_path.as_path(), quant_meta_path.as_ref())?;
    let lookup_meta = load_lookup_meta_hint(
        training_path.as_path(),
        json_source_path(&raw, "lookup_meta").map(|p| resolve_artifact_path(proof_path, p)),
    )?;

    std::env::set_var("PROXYZK_WITNESS_ALLOW_EMPTY_VALUES", "0");
    std::env::set_var("PROXYZK_ALLOW_SOFTMAX_BINDING_MISMATCH", "1");

    let training_witness = load_training_witness(&training_path)?;
    if training_witness.round_trace.is_none() {
        return Err(anyhow!(
            "{proof_type} 缺少 round_trace：无法严格复原 training 电路"
        ));
    }
    if training_witness.round_trace.is_some() && gradient_record.is_none() {
        return Err(anyhow!(
            "{proof_type} 缺少 gradients：无法重建 optimizer/DP 语义约束"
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
    let forward = forward_opt
        .ok_or_else(|| anyhow!("training_witness 缺少 softmax/前向数据，无法导出 EVM proof"))?;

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
    circuit = circuit.with_evm_instances(public_inputs.clone());
    let params_path = json_source_path(&raw, "params")
        .map(|p| resolve_artifact_path(proof_path, p))
        .or_else(|| {
            raw.get("params")
                .and_then(|v| v.as_str())
                .map(PathBuf::from)
                .map(|p| resolve_artifact_path(proof_path, p))
        })
        .ok_or_else(|| anyhow!("proof/source 缺少 params 路径"))?;
    Ok((circuit, public_inputs, params_path, proof_type))
}

fn parse_aggregate_leaves_and_root(aggregate_path: &Path) -> Result<(Vec<Fp>, Fp)> {
    let raw = fs::read_to_string(aggregate_path)
        .with_context(|| format!("读取聚合产物 {:?} 失败", aggregate_path))?;
    let value: Value = serde_json::from_str(&raw)
        .with_context(|| format!("解析聚合产物 {:?} 失败", aggregate_path))?;

    let leaves = value
        .get("leaves")
        .and_then(|v| v.as_array())
        .ok_or_else(|| anyhow!("聚合产物缺少 leaves 数组: {:?}", aggregate_path))?;

    let mut commitments = Vec::with_capacity(leaves.len());
    for (idx, leaf) in leaves.iter().enumerate() {
        let commitment_hex = leaf
            .get("leaf_commitment_hex")
            .or_else(|| leaf.get("value_hex"))
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("聚合产物 leaves[{}] 缺少 leaf_commitment_hex", idx))?;
        commitments.push(fp_from_hex(commitment_hex)?);
    }
    if commitments.len() < 2 {
        return Err(anyhow!("聚合产物叶子数量不足: {}", commitments.len()));
    }

    let root_hex = value
        .get("root_hex")
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow!("聚合产物缺少 root_hex: {:?}", aggregate_path))?;
    let root = fp_from_hex(root_hex)?;
    Ok((commitments, root))
}

/// 从 `proxyzk aggregate` 生成的聚合产物（包含 leaves/root）导出：
/// - `Halo2Verifier.sol`（EVM verifier）
/// - `bundle.json`（包含 calldata / proof / instances）
///
/// 该导出使用 snark-verifier-sdk 的 EvmTranscript（Keccak）生成 proof，与常规 Blake2b/Poseidon transcript 不兼容。
///
/// 注意：
/// - 默认仅输出 Solidity（不强制调用 `solc` 编译 bytecode）；若要编译，设置 `SNARK_VERIFIER_SDK_COMPILE_SOLIDITY=1`。
/// - 若 `solc` 版本过低（pragma 为 `^0.8.0`），请安装/指定较新版本；可用 `SNARK_VERIFIER_SOLC=/path/to/solc` 指定。
/// - `PROXYZK_EVM_SIMULATE=1` 可在本地用 revm 部署并调用一次 verifier（需要 bytecode 可用）。
pub fn export_aggregation_root_onchain_evm(
    params_path: PathBuf,
    aggregate_path: PathBuf,
    out_dir: PathBuf,
    k_override: Option<u32>,
) -> Result<PathBuf> {
    let (leaf_commitments, root_from_aggregate) = parse_aggregate_leaves_and_root(&aggregate_path)?;
    let leaves = leaf_commitments.len();

    let pcs = std::env::var("PROXYZK_EVM_PCS")
        .ok()
        .unwrap_or_else(|| "shplonk".to_string())
        .to_lowercase();
    if pcs != "shplonk" && pcs != "gwc" {
        return Err(anyhow!(
            "不支持的 PROXYZK_EVM_PCS={pcs}，可选: shplonk | gwc"
        ));
    }

    fs::create_dir_all(&out_dir).with_context(|| format!("创建输出目录 {:?} 失败", out_dir))?;
    let sol_path = out_dir.join("Halo2Verifier.sol");
    let bundle_path = out_dir.join("onchain_bundle.json");

    let root_computed =
        crate::circuits::aggregation::recursive_zk::aggregation_root_from_leaves(&leaf_commitments);
    let root = if root_from_aggregate != root_computed {
        eprintln!(
            "⚠️  aggregate.root_hex 与按 AggregationRootOnchainCircuit 规则计算的 root 不一致；将使用 computed_root 生成链上 proof/verifier。\n\
             - aggregate_root = 0x{}\n\
             - computed_root = 0x{}",
            fp_to_hex(&root_from_aggregate),
            fp_to_hex(&root_computed)
        );
        root_computed
    } else {
        root_from_aggregate
    };

    let compact_root_only = std::env::var("PROXYZK_ONCHAIN_COMPACT_ROOT")
        .ok()
        .as_deref()
        == Some("1");

    let (instances, num_instance, evm_proof, deployment_code, circuit_name, params_k) = if compact_root_only {
        let mut generator: ProofGenerator<AggregationRootCircuit> =
            ProofGenerator::new(k_override.unwrap_or(17));
        generator.load_params(&params_path)?;
        let params_k = generator.params_k();
        let k = k_override.unwrap_or(params_k);
        if k != params_k {
            eprintln!(
                "⚠️  k_override={} 与 params_k={} 不一致；导出将使用 params_k",
                k, params_k
            );
        }
        let circuit = AggregationRootCircuit::new(leaf_commitments.clone())
            .map_err(|e| anyhow!("构建 AggregationRootCircuit 失败: {e}"))?;
        let instances: Vec<Vec<Fp>> = vec![vec![root]];
        let num_instance = vec![1usize];

        let (keypair, _cache) = generator.prepare_keypair_cached(
            &circuit,
            format!(
                "onchain_agg_root_compact::k{}::leaves={}",
                generator.params_k(),
                leaves
            ),
        )?;

        if std::env::var("PROXYZK_EVM_DIAG").ok().as_deref() == Some("1") {
            let cs = keypair.vk.cs();
            eprintln!(
                "🧪 evm_diag(cs compact): fixed={} advice={} instance_cols={} challenges={} perm_cols={} lookups={} shuffles={} degree={}",
                cs.num_fixed_columns(),
                cs.num_advice_columns(),
                cs.num_instance_columns(),
                cs.num_challenges(),
                cs.permutation_columns().len(),
                cs.lookups().len(),
                cs.shuffles().len(),
                cs.degree(),
            );
        }
        if std::env::var("PROXYZK_EVM_MOCKPROVER").ok().as_deref() == Some("1") {
            generator
                .verify_circuit(&circuit, instances.clone())
                .map_err(|e| anyhow!("MockProver 验证失败（compact export-onchain-evm）：{e}"))?;
            eprintln!("✅ MockProver 约束通过 (compact, k={})", generator.params_k());
        }

        let evm_proof = if pcs == "gwc" {
            gen_evm_proof_gwc(generator.params()?, &keypair.pk, circuit, instances.clone())
        } else {
            gen_evm_proof_shplonk(generator.params()?, &keypair.pk, circuit, instances.clone())
        };
        let native_verify = if pcs == "gwc" {
            native_verify_evm_proof_gwc::<AggregationRootCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                instances.clone(),
                &evm_proof,
            )
        } else {
            native_verify_evm_proof_shplonk::<AggregationRootCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                instances.clone(),
                &evm_proof,
            )
        };
        if let Err(err) = native_verify {
            eprintln!("⚠️  snark-verifier(native) verify 失败（compact root）：pcs={pcs}, err={err:?}");
        } else {
            eprintln!("✅ snark-verifier(native) verify 通过 (compact root, pcs={pcs})");
        }
        let deployment_code = if pcs == "gwc" {
            gen_evm_verifier_gwc::<AggregationRootCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                Some(sol_path.as_path()),
            )
        } else {
            gen_evm_verifier_shplonk::<AggregationRootCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                Some(sol_path.as_path()),
            )
        };
        (
            instances,
            num_instance,
            evm_proof,
            deployment_code,
            "aggregation_root_onchain_compact".to_string(),
            params_k,
        )
    } else {
        let mut generator: ProofGenerator<AggregationRootOnchainCircuit> =
            ProofGenerator::new(k_override.unwrap_or(17));
        generator.load_params(&params_path)?;
        let params_k = generator.params_k();
        let k = k_override.unwrap_or(params_k);
        if k != params_k {
            eprintln!(
                "⚠️  k_override={} 与 params_k={} 不一致；导出将使用 params_k",
                k, params_k
            );
        }
        let circuit = AggregationRootOnchainCircuit::new(leaf_commitments.clone())
            .map_err(|e| anyhow!("构建 AggregationRootOnchainCircuit 失败: {e}"))?;
        // EVM verifier 需要 num_instance 与 instances：单 instance 列，长度=leaves+1（叶子 commitments + root）
        let instances: Vec<Vec<Fp>> = vec![leaf_commitments
            .iter()
            .chain(std::iter::once(&root))
            .cloned()
            .collect()];
        let num_instance = vec![leaves + 1];

        let (keypair, _cache) = generator.prepare_keypair_cached(
            &circuit,
            format!(
                "onchain_agg_root::k{}::leaves={}",
                generator.params_k(),
                leaves
            ),
        )?;

        if std::env::var("PROXYZK_EVM_DIAG").ok().as_deref() == Some("1") {
            let cs = keypair.vk.cs();
            eprintln!(
                "🧪 evm_diag(cs): fixed={} advice={} instance_cols={} challenges={} perm_cols={} lookups={} shuffles={} degree={}",
                cs.num_fixed_columns(),
                cs.num_advice_columns(),
                cs.num_instance_columns(),
                cs.num_challenges(),
                cs.permutation_columns().len(),
                cs.lookups().len(),
                cs.shuffles().len(),
                cs.degree(),
            );
        }

        if std::env::var("PROXYZK_EVM_MOCKPROVER").ok().as_deref() == Some("1") {
            generator
                .verify_circuit(&circuit, instances.clone())
                .map_err(|e| anyhow!("MockProver 验证失败（export-onchain-evm）：{e}"))?;
            eprintln!("✅ MockProver 约束通过 (k={})", generator.params_k());
        }

        let evm_proof = if pcs == "gwc" {
            gen_evm_proof_gwc(generator.params()?, &keypair.pk, circuit, instances.clone())
        } else {
            gen_evm_proof_shplonk(generator.params()?, &keypair.pk, circuit, instances.clone())
        };
        let native_verify = if pcs == "gwc" {
            native_verify_evm_proof_gwc::<AggregationRootOnchainCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                instances.clone(),
                &evm_proof,
            )
        } else {
            native_verify_evm_proof_shplonk::<AggregationRootOnchainCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                instances.clone(),
                &evm_proof,
            )
        };
        if let Err(err) = native_verify {
            eprintln!(
                "⚠️  snark-verifier(native) verify 失败：这通常意味着 snark-verifier 体系与 split-halo2 proof/PCS 不对齐。\n\
                 - pcs={pcs}\n\
                 - err={err:?}"
            );
        } else {
            eprintln!("✅ snark-verifier(native) verify 通过 (pcs={pcs})");
        }

        let deployment_code = if pcs == "gwc" {
            gen_evm_verifier_gwc::<AggregationRootOnchainCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                Some(sol_path.as_path()),
            )
        } else {
            gen_evm_verifier_shplonk::<AggregationRootOnchainCircuit>(
                generator.params()?,
                &keypair.vk,
                num_instance.clone(),
                Some(sol_path.as_path()),
            )
        };
        (
            instances,
            num_instance,
            evm_proof,
            deployment_code,
            "aggregation_root_onchain".to_string(),
            params_k,
        )
    };

    // 3) 编码 calldata（供链上 verify）
    let calldata = encode_calldata(&instances, &evm_proof);

    // 4) 可选：本地用 revm 部署并调用一次 verifier，确认 calldata 能通过。
    // 需要 `solc` 可用（snark-verifier-sdk 内部会编译 Solidity）。
    if std::env::var("PROXYZK_EVM_SIMULATE").ok().as_deref() == Some("1")
        && !deployment_code.is_empty()
    {
        match evm_verify_result(deployment_code, instances.clone(), evm_proof.clone()) {
            Ok(gas) => eprintln!("✅ evm_simulate: verifier 调用通过，gas={gas}"),
            Err(err) => eprintln!("❌ evm_simulate: verifier 调用失败: {err}"),
        }
    }

    let bundle = OnchainEvmBundle {
        status: "generated".to_string(),
        circuit: circuit_name,
        pcs: pcs.clone(),
        params: params_path.to_string_lossy().into_owned(),
        params_k,
        leaves,
        proof_type: Some("aggregation_root".to_string()),
        source_proof: Some(aggregate_path.to_string_lossy().into_owned()),
        instance_columns: Some(num_instance.clone()),
        instances_hex: instances[0].iter().map(fp_to_hex).collect(),
        proof_hex: hex::encode(&evm_proof),
        calldata_hex: hex::encode(&calldata),
        verifier_sol: sol_path.to_string_lossy().into_owned(),
        contract_name: "Halo2Verifier".to_string(),
    };
    fs::write(&bundle_path, serde_json::to_string_pretty(&bundle)?)
        .with_context(|| format!("写入 bundle {:?} 失败", bundle_path))?;
    Ok(bundle_path)
}

/// 从 training / training_stage 证明 JSON 复原电路，并导出可链上验证的 EVM verifier + calldata。
pub fn export_training_proof_onchain_evm(
    proof_path: PathBuf,
    out_dir: PathBuf,
    k_override: Option<u32>,
) -> Result<PathBuf> {
    let (circuit, instances, params_path, proof_type) =
        build_training_circuit_from_artifact(proof_path.as_path())?;
    let pcs = std::env::var("PROXYZK_EVM_PCS")
        .ok()
        .unwrap_or_else(|| "shplonk".to_string())
        .to_lowercase();
    if pcs != "shplonk" && pcs != "gwc" {
        return Err(anyhow!(
            "不支持的 PROXYZK_EVM_PCS={pcs}，可选: shplonk | gwc"
        ));
    }

    fs::create_dir_all(&out_dir).with_context(|| format!("创建输出目录 {:?} 失败", out_dir))?;
    let sol_path = out_dir.join("Halo2Verifier.sol");
    let bundle_path = out_dir.join("onchain_bundle.json");

    let mut generator: ProofGenerator<TrainingEnhancedCircuit> =
        ProofGenerator::new(k_override.unwrap_or(17));
    generator.load_params(&params_path)?;
    let params_k = generator.params_k();
    let num_instance: Vec<usize> = instances.iter().map(|col| col.len()).collect();

    let key_tag = format!(
        "onchain_training::{}::k{}::shape={:?}",
        proof_type,
        params_k,
        num_instance
    );
    let (keypair, _cache) = generator.prepare_keypair_cached(&circuit, key_tag)?;

    if std::env::var("PROXYZK_EVM_MOCKPROVER").ok().as_deref() == Some("1") {
        generator
            .verify_circuit(&circuit, instances.clone())
            .map_err(|e| anyhow!("MockProver 验证失败（training export-onchain-evm）：{e}"))?;
        eprintln!("✅ MockProver 约束通过 (k={})", generator.params_k());
    }

    let evm_proof = if pcs == "gwc" {
        gen_evm_proof_gwc(generator.params()?, &keypair.pk, circuit, instances.clone())
    } else {
        gen_evm_proof_shplonk(generator.params()?, &keypair.pk, circuit, instances.clone())
    };

    let native_verify = if pcs == "gwc" {
        native_verify_evm_proof_gwc::<TrainingEnhancedCircuit>(
            generator.params()?,
            &keypair.vk,
            num_instance.clone(),
            instances.clone(),
            &evm_proof,
        )
    } else {
        native_verify_evm_proof_shplonk::<TrainingEnhancedCircuit>(
            generator.params()?,
            &keypair.vk,
            num_instance.clone(),
            instances.clone(),
            &evm_proof,
        )
    };
    if let Err(err) = native_verify {
        eprintln!(
            "⚠️  snark-verifier(native) verify 失败：pcs={pcs}, proof_type={proof_type}, err={err:?}"
        );
    } else {
        eprintln!("✅ snark-verifier(native) verify 通过 (pcs={pcs}, type={proof_type})");
    }

    let deployment_code = if pcs == "gwc" {
        gen_evm_verifier_gwc::<TrainingEnhancedCircuit>(
            generator.params()?,
            &keypair.vk,
            num_instance.clone(),
            Some(sol_path.as_path()),
        )
    } else {
        gen_evm_verifier_shplonk::<TrainingEnhancedCircuit>(
            generator.params()?,
            &keypair.vk,
            num_instance.clone(),
            Some(sol_path.as_path()),
        )
    };

    let calldata = encode_calldata(&instances, &evm_proof);
    if std::env::var("PROXYZK_EVM_SIMULATE").ok().as_deref() == Some("1")
        && !deployment_code.is_empty()
    {
        match evm_verify_result(deployment_code, instances.clone(), evm_proof.clone()) {
            Ok(gas) => eprintln!("✅ evm_simulate: verifier 调用通过，gas={gas}"),
            Err(err) => eprintln!("❌ evm_simulate: verifier 调用失败: {err}"),
        }
    }

    let bundle = OnchainEvmBundle {
        status: "generated".to_string(),
        circuit: format!("{proof_type}_onchain"),
        pcs: pcs.clone(),
        params: params_path.to_string_lossy().into_owned(),
        params_k,
        leaves: 0,
        proof_type: Some(proof_type),
        source_proof: Some(proof_path.to_string_lossy().into_owned()),
        instance_columns: Some(num_instance),
        instances_hex: instances.iter().flatten().map(fp_to_hex).collect(),
        proof_hex: hex::encode(&evm_proof),
        calldata_hex: hex::encode(&calldata),
        verifier_sol: sol_path.to_string_lossy().into_owned(),
        contract_name: "Halo2Verifier".to_string(),
    };
    fs::write(&bundle_path, serde_json::to_string_pretty(&bundle)?)
        .with_context(|| format!("写入 bundle {:?} 失败", bundle_path))?;
    Ok(bundle_path)
}

#[cfg(all(
    test,
    any(feature = "onchain_evm", feature = "onchain_evm_snark_verifier")
))]
mod tests {
    use super::*;
    use halo2_proofs::{
        dev::MockProver,
        halo2curves::bn256::Bn256,
        plonk::{keygen_pk, keygen_vk},
        poly::kzg::commitment::ParamsKZG,
    };
    use rand::rngs::OsRng;

    #[test]
    fn aggregation_root_onchain_circuit_mockprover_ok() {
        let k = 10u32;
        let leaves = vec![Fp::from(1u64), Fp::from(2u64), Fp::from(3u64)];
        let root =
            crate::circuits::aggregation::recursive_zk::aggregation_root_from_leaves(&leaves);
        let instances: Vec<Vec<Fp>> = vec![leaves
            .iter()
            .copied()
            .chain(std::iter::once(root))
            .collect()];

        let circuit = AggregationRootOnchainCircuit::new(leaves).unwrap();
        let prover = MockProver::run(k, &circuit, instances).unwrap();
        prover.verify().unwrap();
    }

    #[test]
    fn evm_transcript_proof_native_verify_ok_shplonk() {
        let k = 10u32;
        let leaves = vec![Fp::from(11u64), Fp::from(22u64), Fp::from(33u64)];
        let root =
            crate::circuits::aggregation::recursive_zk::aggregation_root_from_leaves(&leaves);
        let instances: Vec<Vec<Fp>> = vec![leaves
            .iter()
            .copied()
            .chain(std::iter::once(root))
            .collect()];
        let num_instance = vec![leaves.len() + 1];

        let params = ParamsKZG::<Bn256>::setup(k, OsRng);
        let circuit = AggregationRootOnchainCircuit::new(leaves).unwrap();
        let vk = keygen_vk(&params, &circuit).unwrap();
        let pk = keygen_pk(&params, vk.clone(), &circuit).unwrap();

        // Generate a proof that is EVM-verifier compatible (Keccak/EvmTranscript).
        let proof = snark_verifier_sdk::evm::gen_evm_proof_shplonk(
            &params,
            &pk,
            circuit,
            instances.clone(),
        );

        // Verify using snark-verifier's native loader (same logic as EVM verifier).
        snark_verifier_sdk::evm::native_verify_evm_proof_shplonk::<AggregationRootOnchainCircuit>(
            &params,
            &vk,
            num_instance,
            instances,
            &proof,
        )
        .unwrap();
    }
}
