//! Nova / Halo2 阶段化折叠驱动。
//!
//! Nova / Halo2 阶段化折叠驱动。
//!
//! Rust 端会在 staged 证明目录下输出 `stage_hash_records/`：
//! - `manifest.json`（包含 stages 数组）
//! - `stage{idx}_hash.json`（每阶段快照，便于外部流水线发现/校验）
//!
//! 该目录不再包含/依赖“层间 Poseidon 哈希链（hash_chain）”字段；
//! 阶段间一致性只依赖 stage boundary 的 `input_hash/output_hash`。

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use bincode;
use halo2curves::ff::{FromUniformBytes, PrimeField};
use log::{debug, info, warn};
use nova_snark::{
    frontend::{num::AllocatedNum, ConstraintSystem, SynthesisError},
    nova::{CompressedSNARK, PublicParams, RecursiveSNARK},
    provider::{ipa_pc::EvaluationEngine as IpaEvaluationEngine, PallasEngine, VestaEngine},
    spartan::snark::RelaxedR1CSSNARK,
    traits::{circuit::StepCircuit, snark::RelaxedR1CSSNARKTrait, Engine, Group},
};
use serde_json::{json, Map as JsonMap, Value as JsonValue};

use crate::utils::forward::LayerTilePlan;

#[derive(Clone, Debug, Default)]
pub struct StageTileInfo {
    pub layer_name: Option<String>,
    pub tile_id: Option<String>,
    pub tile_index: Option<usize>,
    pub grid_row: Option<usize>,
    pub grid_col: Option<usize>,
    pub row_range: Option<[usize; 2]>,
    pub col_range: Option<[usize; 2]>,
}

impl StageTileInfo {
    pub fn scope_label(&self) -> Option<String> {
        if let Some(id) = &self.tile_id {
            if !id.is_empty() {
                return Some(id.clone());
            }
        }
        if let Some(idx) = self.tile_index {
            return Some(format!("tile{idx:03}"));
        }
        match (self.grid_row, self.grid_col) {
            (Some(r), Some(c)) => Some(format!("r{r:03}_c{c:03}")),
            _ => None,
        }
    }

    pub fn describe(&self) -> Option<String> {
        let layer = self.layer_name.as_deref().unwrap_or("");
        if let Some(scope) = self.scope_label() {
            if layer.is_empty() {
                return Some(scope);
            }
            return Some(format!("{layer}::{scope}"));
        }
        if layer.is_empty() {
            None
        } else {
            Some(layer.to_string())
        }
    }
}

fn parse_range_from_value(value: Option<&JsonValue>) -> Option<[usize; 2]> {
    let arr = value?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let start = arr[0].as_u64()? as usize;
    let end = arr[1].as_u64()? as usize;
    Some([start, end])
}

fn parse_tile_info_node(node: Option<&JsonValue>) -> Option<StageTileInfo> {
    let obj = node?.as_object()?;
    let mut info = StageTileInfo::default();
    info.layer_name = obj
        .get("layer_name")
        .and_then(|value| value.as_str())
        .map(|s| s.to_string());
    info.tile_id = obj
        .get("tile_id")
        .and_then(|value| value.as_str())
        .map(|s| s.to_string());
    info.tile_index = obj
        .get("tile_index")
        .and_then(|value| value.as_u64())
        .map(|v| v as usize);
    info.grid_row = obj
        .get("grid_row")
        .and_then(|value| value.as_u64())
        .map(|v| v as usize);
    info.grid_col = obj
        .get("grid_col")
        .and_then(|value| value.as_u64())
        .map(|v| v as usize);
    info.row_range = parse_range_from_value(obj.get("row_range"));
    info.col_range = parse_range_from_value(obj.get("col_range"));
    Some(info)
}

fn parse_tile_plan_node(node: Option<&JsonValue>) -> Option<LayerTilePlan> {
    let value = node?;
    serde_json::from_value(value.clone()).ok()
}

/// 单个阶段哈希记录的规范化表示。
#[derive(Clone, Debug)]
pub struct StageHashRecord {
    pub source: PathBuf,
    pub stage_index: usize,
    pub stage_name: String,
    pub segment: Option<String>,
    pub client: Option<u32>,
    pub round: Option<u32>,
    pub proof_path: Option<PathBuf>,
    pub public_inputs_path: Option<PathBuf>,
    pub witness_name: Option<String>,
    pub input_hash: Option<String>,
    pub output_hash: Option<String>,
    pub layer_range: Option<[usize; 2]>,
    pub elapsed_ms: Option<u64>,
    pub proof_size_bytes: Option<u64>,
    pub model_input_len: Option<usize>,
    pub model_output_len: Option<usize>,
    pub tile: Option<StageTileInfo>,
    pub tile_plan: Option<LayerTilePlan>,
}

impl StageHashRecord {
    fn from_json(source: PathBuf, base_dir: &Path, payload: JsonValue) -> Result<Self> {
        let map = payload
            .as_object()
            .ok_or_else(|| anyhow!("stage hash 记录必须是 JSON object: {:?}", source))?;

        let stage_index = pick_u32(map, &["stage_index", "index", "stage"])
            .ok_or_else(|| anyhow!("stage 记录缺少 stage_index: {:?}", source))?;
        let stage_name = pick_string(map, &["stage_name", "name", "layer"])
            .unwrap_or_else(|| format!("stage_{stage_index:03}"));
        let segment = pick_string(map, &["segment", "patch"]);
        let client = pick_u32(map, &["client", "client_id"]);
        let round = pick_u32(map, &["round", "round_id"]);
        let witness_name = pick_string(map, &["witness", "witness_name"]);
        let input_hash = pick_string(map, &["input_hash", "stage_input_hash"]);
        let output_hash = pick_string(map, &["output_hash", "stage_output_hash"])
            .or_else(|| pick_string(map, &["poseidon_hash", "hash"]));
        let layer_range = pick_layer_range(map, &["layer_range"]);
        let elapsed_ms = pick_u64(map, &["elapsed_ms", "duration_ms", "elapsed"]);
        let proof_size_bytes = pick_u64(map, &["proof_size_bytes", "proof_size", "proof_bytes"]);
        let model_input_len = pick_usize(map, &["model_input_len", "model_input_length"]);
        let model_output_len = pick_usize(
            map,
            &[
                "model_output_len",
                "model_output_length",
                "model_output_size",
            ],
        );

        let proof_path = pick_path(map, &["proof_path", "proof"], base_dir)?;
        let public_inputs_path =
            pick_path(map, &["public_inputs_path", "public_inputs"], base_dir)?;

        Ok(Self {
            source,
            stage_index: stage_index as usize,
            stage_name,
            segment,
            client,
            round,
            proof_path,
            public_inputs_path,
            witness_name,
            input_hash: input_hash.map(normalize_hex),
            output_hash: output_hash.map(normalize_hex),
            layer_range,
            elapsed_ms,
            proof_size_bytes,
            model_input_len,
            model_output_len,
            tile: parse_tile_info_node(map.get("tile")),
            tile_plan: parse_tile_plan_node(map.get("tile_plan")),
        })
    }
}

#[derive(Clone, Debug, Default)]
struct StageHashSnapshot {
    input_hash: Option<String>,
    output_hash: Option<String>,
    model_input_len: Option<usize>,
    model_output_len: Option<usize>,
    tile: Option<StageTileInfo>,
    tile_plan: Option<LayerTilePlan>,
}

fn load_stage_hash_snapshot(
    base_dir: &Path,
    stage_index: usize,
) -> Result<Option<StageHashSnapshot>> {
    let path = base_dir.join(format!("stage{stage_index:02}_hash.json"));
    if !path.exists() {
        return Ok(None);
    }
    let data =
        fs::read_to_string(&path).with_context(|| format!("读取阶段 hash 文件 {:?} 失败", path))?;
    if data.trim().is_empty() {
        return Ok(None);
    }
    let value: JsonValue = serde_json::from_str(&data)
        .with_context(|| format!("解析阶段 hash 文件 {:?} 失败", path))?;
    let map = value
        .as_object()
        .ok_or_else(|| anyhow!("阶段 hash 文件 {:?} 必须为 JSON 对象", path))?;
    Ok(Some(StageHashSnapshot {
        input_hash: pick_string(map, &["input_hash", "stage_input_hash"]),
        output_hash: pick_string(map, &["output_hash", "stage_output_hash"]),
        model_input_len: pick_usize(map, &["model_input_len", "model_input_length"]),
        model_output_len: pick_usize(map, &["model_output_len", "model_output_length"]),
        tile: parse_tile_info_node(map.get("tile")),
        tile_plan: parse_tile_plan_node(map.get("tile_plan")),
    }))
}

/// 阶段记录清单。
#[derive(Clone, Debug)]
pub struct StageHashManifest {
    base_dir: PathBuf,
    records: Vec<StageHashRecord>,
}

impl StageHashManifest {
    /// 从 `stage_hash_records/` 目录加载所有阶段记录。
    pub fn load(dir: impl AsRef<Path>) -> Result<Option<Self>> {
        let dir = dir.as_ref();
        if !dir.exists() {
            return Ok(None);
        }
        if !dir.is_dir() {
            return Err(anyhow!("{:?} 不是目录", dir));
        }
        let base_dir = dir.to_path_buf();

        let snapshot_records = Self::load_snapshot_records(dir)?;
        if !snapshot_records.is_empty() {
            info!(
                "[nova] 已使用 stage_hash.json 快照构建 StageHashManifest (records={})",
                snapshot_records.len()
            );
            return Ok(Some(Self {
                base_dir,
                records: snapshot_records,
            }));
        }

        let manifest_file = dir.join("manifest.json");
        if manifest_file.exists() {
            let data = fs::read_to_string(&manifest_file)
                .with_context(|| format!("读取阶段 manifest {:?} 失败", manifest_file))?;
            let value: JsonValue = serde_json::from_str(&data)
                .with_context(|| format!("解析阶段 manifest {:?} 失败", manifest_file))?;
            if let Some(stage_array) = value.get("stages").and_then(|v| v.as_array()) {
                let mut records = Vec::new();
                for stage in stage_array {
                    match StageHashRecord::from_json(manifest_file.clone(), dir, stage.clone()) {
                        Ok(record) => records.push(record),
                        Err(err) => warn!("阶段 manifest 条目无法解析: {err}"),
                    }
                }
                if records.is_empty() {
                    warn!(
                        "阶段 manifest {:?} 未包含可用记录，尝试读取单独 stage*.json",
                        manifest_file
                    );
                } else {
                    records.sort_by_key(|rec| rec.stage_index);
                    return Ok(Some(Self {
                        base_dir: base_dir.clone(),
                        records,
                    }));
                }
            } else {
                warn!(
                    "阶段 manifest {:?} 缺少 stages 数组，尝试读取单独 stage*.json",
                    manifest_file
                );
            }
        }

        let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .filter(|path| {
                if path.file_name().and_then(|s| s.to_str()) == Some("manifest.json") {
                    return false;
                }
                path.extension()
                    .and_then(|ext| ext.to_str())
                    .map(|ext| ext.eq_ignore_ascii_case("json"))
                    .unwrap_or(false)
            })
            .collect();
        entries.sort();

        let mut records = Vec::new();
        for path in entries {
            let data = fs::read_to_string(&path)
                .with_context(|| format!("读取阶段记录 {:?} 失败", path))?;
            if data.trim().is_empty() {
                warn!("阶段记录 {:?} 内容为空，已跳过", path);
                continue;
            }
            let value: JsonValue = serde_json::from_str(&data)
                .with_context(|| format!("解析阶段记录 {:?} 失败", path))?;
            match StageHashRecord::from_json(path.clone(), &base_dir, value) {
                Ok(record) => records.push(record),
                Err(err) => {
                    warn!("阶段记录 {:?} 无法解析: {err}", path);
                }
            }
        }

        if records.is_empty() {
            return Ok(None);
        }
        records.sort_by_key(|rec| rec.stage_index);
        Ok(Some(Self { base_dir, records }))
    }

    pub fn records(&self) -> &[StageHashRecord] {
        &self.records
    }

    pub fn into_records(self) -> Vec<StageHashRecord> {
        self.records
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    fn load_snapshot_records(dir: &Path) -> Result<Vec<StageHashRecord>> {
        let mut records = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = match entry {
                Ok(entry) => entry.path(),
                Err(err) => {
                    warn!("遍历阶段目录 {:?} 失败: {err}", dir);
                    continue;
                }
            };
            if !is_hash_snapshot_file(&path) {
                continue;
            }
            let data = fs::read_to_string(&path)
                .with_context(|| format!("读取阶段 hash 快照 {:?} 失败", path))?;
            if data.trim().is_empty() {
                warn!("阶段 hash 快照 {:?} 为空，已跳过", path);
                continue;
            }
            let value: JsonValue = serde_json::from_str(&data)
                .with_context(|| format!("解析阶段 hash 快照 {:?} 失败", path))?;
            match StageHashRecord::from_json(path.clone(), dir, value) {
                Ok(record) => records.push(record),
                Err(err) => warn!("阶段 hash 快照 {:?} 无法解析: {err}", path),
            }
        }
        records.sort_by_key(|rec| rec.stage_index);
        Ok(records)
    }
}

fn is_hash_snapshot_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    name.ends_with("_hash.json")
}

/// Nova 折叠调度条目：包含阶段证明与哈希绑定。
#[derive(Clone, Debug)]
pub struct StageHashBinding {
    pub stage_index: usize,
    pub stage_name: String,
    pub proof_path: PathBuf,
    pub public_inputs_path: Option<PathBuf>,
    pub input_hash: Option<[u8; 32]>,
    pub output_hash: Option<[u8; 32]>,
    pub layer_range: Option<[usize; 2]>,
    pub elapsed_ms: Option<u64>,
    pub proof_size_bytes: Option<u64>,
    pub input_hash_hex: Option<String>,
    pub output_hash_hex: Option<String>,
    pub model_input_len: Option<usize>,
    pub model_output_len: Option<usize>,
    pub tile: Option<StageTileInfo>,
    pub tile_plan: Option<LayerTilePlan>,
}

impl StageHashBinding {
    fn from_record(record: &StageHashRecord, base_dir: &Path) -> Result<Option<Self>> {
        let proof_path = match &record.proof_path {
            Some(path) => path.clone(),
            None => return Ok(None),
        };
        let snapshot =
            load_stage_hash_snapshot(base_dir, record.stage_index)?.ok_or_else(|| {
                anyhow!(
                    "阶段 {} (idx={}) 缺少 stage_hash.json，Nova driver 无法建立链路",
                    record.stage_name,
                    record.stage_index
                )
            })?;
        let snapshot_input_hex = snapshot.input_hash.clone();
        let snapshot_output_hex = snapshot.output_hash.clone();
        let manifest_input = record.input_hash.clone();
        let manifest_output = record.output_hash.clone();
        let final_input_hex = manifest_input
            .clone()
            .or(snapshot_input_hex.clone())
            .ok_or_else(|| anyhow!("阶段 {} 缺少 input_hash", record.stage_name))?;
        let final_output_hex = manifest_output
            .clone()
            .or(snapshot_output_hex.clone())
            .ok_or_else(|| anyhow!("阶段 {} 缺少 output_hash", record.stage_name))?;

        let ensure_consistency =
            |label: &str, candidate: &Option<String>, final_hex: &String| -> Result<()> {
                if let Some(candidate_hex) = candidate.as_ref() {
                    if normalize_hex(candidate_hex.clone()) != normalize_hex(final_hex.clone()) {
                        return Err(anyhow!(
                            "阶段 {} {label} 与阶段边界哈希记录不一致",
                            record.stage_name
                        ));
                    }
                }
                Ok(())
            };

        ensure_consistency("manifest.input_hash", &manifest_input, &final_input_hex)?;
        ensure_consistency("manifest.output_hash", &manifest_output, &final_output_hex)?;
        ensure_consistency(
            "hash_file.input_hash",
            &snapshot_input_hex,
            &final_input_hex,
        )?;
        ensure_consistency(
            "hash_file.output_hash",
            &snapshot_output_hex,
            &final_output_hex,
        )?;

        let input_hash = Some(
            parse_hex_32(&final_input_hex)
                .with_context(|| format!("解析阶段 {} input_hash 失败", record.stage_name))?,
        );
        let output_hash = Some(
            parse_hex_32(&final_output_hex)
                .with_context(|| format!("解析阶段 {} output_hash 失败", record.stage_name))?,
        );
        Ok(Some(Self {
            stage_index: record.stage_index,
            stage_name: record.stage_name.clone(),
            proof_path,
            public_inputs_path: record.public_inputs_path.clone(),
            input_hash,
            output_hash,
            layer_range: record.layer_range,
            elapsed_ms: record.elapsed_ms,
            proof_size_bytes: record.proof_size_bytes,
            input_hash_hex: Some(normalize_hex(final_input_hex)),
            output_hash_hex: Some(normalize_hex(final_output_hex)),
            model_input_len: record.model_input_len.or(snapshot.model_input_len),
            model_output_len: record.model_output_len.or(snapshot.model_output_len),
            tile: snapshot.tile.or_else(|| record.tile.clone()),
            tile_plan: snapshot.tile_plan.or_else(|| record.tile_plan.clone()),
        }))
    }

    fn label(&self) -> String {
        if let Some(tile) = &self.tile {
            if let Some(desc) = tile.describe() {
                return format!("{} [{}]", self.stage_name, desc);
            }
        }
        self.stage_name.clone()
    }
}

/// Nova 折叠调度列表。
#[derive(Clone, Debug)]
pub struct NovaFoldingSchedule {
    bindings: Vec<StageHashBinding>,
}

impl NovaFoldingSchedule {
    pub fn try_from_manifest(manifest: &StageHashManifest) -> Result<Self> {
        let mut bindings = Vec::new();
        for record in manifest.records() {
            match StageHashBinding::from_record(record, manifest.base_dir())? {
                Some(binding) => bindings.push(binding),
                None => {
                    warn!(
                        "阶段 {} (idx={}) 缺少 proof_path，已跳过",
                        record.stage_name, record.stage_index
                    );
                }
            }
        }
        if bindings.is_empty() {
            return Err(anyhow!("manifest 中没有可用的阶段记录"));
        }
        bindings.sort_by_key(|binding| binding.stage_index);
        Self::verify_chain(&bindings)?;
        Ok(Self { bindings })
    }

    pub fn len(&self) -> usize {
        self.bindings.len()
    }

    pub fn bindings(&self) -> &[StageHashBinding] {
        &self.bindings
    }
}

impl NovaFoldingSchedule {
    fn verify_chain(bindings: &[StageHashBinding]) -> Result<()> {
        if bindings.is_empty() {
            return Ok(());
        }
        let mut prev_output: Option<[u8; 32]> = None;
        let mut prev_output_len: Option<usize> = None;
        for binding in bindings {
            let label = binding.label();
            let input = binding
                .input_hash
                .ok_or_else(|| anyhow!("阶段 {} 缺少 input_hash", label))?;
            if let Some(prev) = prev_output {
                if prev != input {
                    return Err(anyhow!("阶段 {} 输入哈希与上一阶段输出不匹配", label));
                }
            }
            if let (Some(prev_len), Some(curr_len)) = (prev_output_len, binding.model_input_len) {
                if prev_len != curr_len {
                    return Err(anyhow!(
                        "阶段 {} 输入长度 ({}) 与上一阶段输出长度 ({}) 不一致",
                        label,
                        curr_len,
                        prev_len
                    ));
                }
            }
            prev_output = binding.output_hash;
            prev_output_len = binding.model_output_len;
        }
        Ok(())
    }
}

/// Nova 推理驱动：负责从阶段记录生成折叠结果。
#[derive(Clone, Debug)]
pub struct NovaInferenceDriver {
    manifest: StageHashManifest,
    schedule: NovaFoldingSchedule,
}

type NovaEngine1 = PallasEngine;
type NovaEngine2 = VestaEngine;
type NovaCircuit = NovaStageCircuit<<NovaEngine1 as Engine>::GE>;
type NovaScalar = <NovaEngine1 as Engine>::Scalar;
type NovaEE1 = IpaEvaluationEngine<NovaEngine1>;
type NovaEE2 = IpaEvaluationEngine<NovaEngine2>;
type NovaSNARK1 = RelaxedR1CSSNARK<NovaEngine1, NovaEE1>;
type NovaSNARK2 = RelaxedR1CSSNARK<NovaEngine2, NovaEE2>;

impl NovaInferenceDriver {
    /// 根据 `stage_hash_records` 目录发现阶段数据。
    pub fn discover(stage_dir: impl AsRef<Path>) -> Result<Option<Self>> {
        let manifest = match StageHashManifest::load(stage_dir)? {
            Some(manifest) => manifest,
            None => return Ok(None),
        };
        let schedule = NovaFoldingSchedule::try_from_manifest(&manifest)?;
        Ok(Some(Self { manifest, schedule }))
    }

    pub fn stage_count(&self) -> usize {
        self.schedule.len()
    }

    pub fn schedule(&self) -> &NovaFoldingSchedule {
        &self.schedule
    }

    pub fn manifest(&self) -> &StageHashManifest {
        &self.manifest
    }

    /// 将阶段证明顺序折叠为单个 Nova 产物（当前实现：串联校验并生成摘要）。
    pub fn fold(&self) -> Result<PathBuf> {
        let circuits = self.build_stage_circuits()?;
        if circuits.is_empty() {
            return Err(anyhow!("Nova 调度为空，无法折叠"));
        }
        info!(
            "NovaInferenceDriver: 开始 Nova 折叠 (stages = {})",
            circuits.len()
        );
        let stage_dir = self.manifest.base_dir();
        let fold_bin = stage_dir.join("nova_fold.bin");
        let fold_vk = stage_dir.join("nova_fold.vk");
        let fold_json = stage_dir.join("nova_fold.json");

        let initial_state = circuits
            .first()
            .map(|c| c.expected_input)
            .ok_or_else(|| anyhow!("Nova 阶段电路为空"))?;
        let final_state = circuits
            .last()
            .map(|c| c.expected_output)
            .unwrap_or(initial_state);

        let base_circuit = circuits
            .first()
            .cloned()
            .ok_or_else(|| anyhow!("Nova 阶段电路为空"))?;

        let pp = PublicParams::<NovaEngine1, NovaEngine2, NovaCircuit>::setup(
            &base_circuit,
            &*NovaSNARK1::ck_floor(),
            &*NovaSNARK2::ck_floor(),
        )?;
        let mut recursive_snark = RecursiveSNARK::<NovaEngine1, NovaEngine2, NovaCircuit>::new(
            &pp,
            &base_circuit,
            &[initial_state],
        )?;
        for circuit in circuits.iter() {
            let stage_start = Instant::now();
            recursive_snark.prove_step(&pp, circuit)?;
            debug!(
                "NovaRecursiveSNARK::prove_step stage {} ({}) took {:?}",
                circuit.stage_index,
                circuit.stage_name,
                stage_start.elapsed()
            );
        }
        recursive_snark.verify(&pp, circuits.len(), &[initial_state])?;
        let (pk, vk) = CompressedSNARK::<
            NovaEngine1,
            NovaEngine2,
            NovaCircuit,
            NovaSNARK1,
            NovaSNARK2,
        >::setup(&pp)?;
        let compressed = CompressedSNARK::<
            NovaEngine1,
            NovaEngine2,
            NovaCircuit,
            NovaSNARK1,
            NovaSNARK2,
        >::prove(&pp, &pk, &recursive_snark)?;
        compressed.verify(&vk, circuits.len(), &[initial_state])?;

        let proof_bytes = bincode::serialize(&compressed)?;
        fs::write(&fold_bin, &proof_bytes)
            .with_context(|| format!("写入 Nova 折叠 proof {:?} 失败", fold_bin))?;
        let vk_bytes = bincode::serialize(&vk)?;
        fs::write(&fold_vk, &vk_bytes)
            .with_context(|| format!("写入 Nova 折叠 vk {:?} 失败", fold_vk))?;

        let stage_snapshot: Vec<JsonValue> = self
            .schedule
            .bindings()
            .iter()
            .map(|binding| {
                json!({
                    "stage_index": binding.stage_index,
                    "stage_name": binding.stage_name,
                    "input_hash": binding.input_hash_hex,
                    "output_hash": binding.output_hash_hex,
                    "layer_range": binding.layer_range,
                    "elapsed_ms": binding.elapsed_ms,
                    "proof_size_bytes": binding.proof_size_bytes,
                })
            })
            .collect();

        let summary = json!({
            "status": "generated",
            "proof_type": "nova_fold",
            "stage_count": circuits.len(),
            "initial_state_hex": scalar_to_hex(&initial_state),
            "final_state_hex": scalar_to_hex(&final_state),
            "compressed_proof_path": fold_bin.to_string_lossy(),
            "compressed_proof_bytes": proof_bytes.len(),
            "vk_path": fold_vk.to_string_lossy(),
            "vk_bytes": vk_bytes.len(),
            "engine": "pallas-vesta",
            "stages": stage_snapshot,
        });
        fs::write(&fold_json, serde_json::to_string_pretty(&summary)?)
            .with_context(|| format!("写入 Nova 折叠产物 {:?} 失败", fold_json))?;
        info!("✅ Nova 折叠完成，输出 {:?}", fold_json);
        Ok(fold_json)
    }

    fn build_stage_circuits(&self) -> Result<Vec<NovaCircuit>> {
        let mut circuits = Vec::new();
        for binding in self.schedule.bindings() {
            let circuit = NovaStageCircuit::try_from_binding(binding)?;
            circuits.push(circuit);
        }
        Ok(circuits)
    }
}

fn normalize_hex(input: String) -> String {
    let trimmed = input.trim();
    if trimmed.starts_with("0x") || trimmed.starts_with("0X") {
        trimmed.to_ascii_lowercase()
    } else {
        format!("0x{}", trimmed.to_ascii_lowercase())
    }
}

fn pick_string(map: &JsonMap<String, JsonValue>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|key| {
        map.get(*key).and_then(|value| match value {
            JsonValue::String(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            _ => None,
        })
    })
}

fn pick_u32(map: &JsonMap<String, JsonValue>, keys: &[&str]) -> Option<u32> {
    keys.iter().find_map(|key| {
        map.get(*key).and_then(|value| match value {
            JsonValue::Number(num) => num.as_u64().map(|v| v as u32),
            JsonValue::String(s) => s.parse::<u32>().ok(),
            _ => None,
        })
    })
}

fn pick_u64(map: &JsonMap<String, JsonValue>, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|key| {
        map.get(*key).and_then(|value| match value {
            JsonValue::Number(num) => num.as_u64(),
            JsonValue::String(s) => s.parse::<u64>().ok(),
            _ => None,
        })
    })
}

fn pick_usize(map: &JsonMap<String, JsonValue>, keys: &[&str]) -> Option<usize> {
    pick_u64(map, keys).map(|v| v as usize)
}

fn pick_path(
    map: &JsonMap<String, JsonValue>,
    keys: &[&str],
    base_dir: &Path,
) -> Result<Option<PathBuf>> {
    if let Some(raw) = pick_string(map, keys) {
        let path = PathBuf::from(raw);
        if path.is_absolute() {
            Ok(Some(path))
        } else {
            Ok(Some(base_dir.join(path)))
        }
    } else {
        Ok(None)
    }
}

fn pick_layer_range(map: &JsonMap<String, JsonValue>, keys: &[&str]) -> Option<[usize; 2]> {
    keys.iter().find_map(|key| {
        map.get(*key).and_then(|value| match value {
            JsonValue::Array(items) if items.len() == 2 => {
                let start = items[0].as_u64()? as usize;
                let end = items[1].as_u64()? as usize;
                Some([start, end])
            }
            _ => None,
        })
    })
}

fn parse_hex_32(hex: &str) -> Result<[u8; 32]> {
    let trimmed = hex.trim().trim_start_matches("0x").trim_start_matches("0X");
    let mut bytes =
        hex::decode(trimmed).with_context(|| format!("无法解析十六进制字符串: {hex}"))?;
    if bytes.len() > 32 {
        return Err(anyhow!("hex 长度超过 32 字节 ({}): {}", bytes.len(), hex));
    }
    if bytes.len() < 32 {
        let mut padded = vec![0u8; 32 - bytes.len()];
        padded.extend_from_slice(&bytes);
        bytes = padded;
    }
    let mut buf = [0u8; 32];
    buf.copy_from_slice(&bytes);
    Ok(buf)
}

#[derive(Clone, Debug)]
struct NovaStageCircuit<G: Group> {
    expected_input: G::Scalar,
    expected_output: G::Scalar,
    stage_index: usize,
    stage_name: String,
}

impl NovaStageCircuit<<NovaEngine1 as Engine>::GE> {
    fn try_from_binding(binding: &StageHashBinding) -> Result<Self> {
        let input = binding
            .input_hash
            .as_ref()
            .ok_or_else(|| anyhow!("阶段 {} 缺少 input_hash", binding.stage_name))?;
        let output = binding
            .output_hash
            .as_ref()
            .ok_or_else(|| anyhow!("阶段 {} 缺少 output_hash", binding.stage_name))?;
        Ok(Self {
            expected_input: scalar_from_hash_bytes(input),
            expected_output: scalar_from_hash_bytes(output),
            stage_index: binding.stage_index,
            stage_name: binding.label(),
        })
    }
}

impl<G: Group> StepCircuit<G::Scalar> for NovaStageCircuit<G> {
    fn arity(&self) -> usize {
        1
    }

    fn synthesize<CS: ConstraintSystem<G::Scalar>>(
        &self,
        cs: &mut CS,
        z_in: &[AllocatedNum<G::Scalar>],
    ) -> Result<Vec<AllocatedNum<G::Scalar>>, SynthesisError> {
        if z_in.len() != 1 {
            return Err(SynthesisError::Unsatisfiable);
        }
        let expected_input = AllocatedNum::alloc(
            cs.namespace(|| format!("stage{}_input", self.stage_index)),
            || Ok(self.expected_input),
        )?;
        cs.enforce(
            || format!("stage{}_link_input", self.stage_index),
            |lc| lc + expected_input.get_variable(),
            |lc| lc + CS::one(),
            |lc| lc + z_in[0].get_variable(),
        );
        let output = AllocatedNum::alloc(
            cs.namespace(|| format!("stage{}_output", self.stage_index)),
            || Ok(self.expected_output),
        )?;
        Ok(vec![output])
    }
}

fn scalar_from_hash_bytes(bytes: &[u8; 32]) -> NovaScalar {
    let mut wide = [0u8; 64];
    wide[64 - 32..].copy_from_slice(bytes);
    NovaScalar::from_uniform_bytes(&wide)
}

fn scalar_to_hex(value: &NovaScalar) -> String {
    let repr = value.to_repr();
    format!("0x{}", hex::encode(repr.as_ref()))
}
